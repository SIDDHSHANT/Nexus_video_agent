import importlib.util
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import requests
from dotenv import load_dotenv
from pydub import AudioSegment

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Sarvam's sync STT-translate API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (with a 5s safety margin) before sending.
SARVAM_PIECE_SECONDS = 25
SARVAM_MAX_WORKERS = 4

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

_models: dict[tuple[str, str], object] = {}


def _has_faster_whisper() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def load_model(model_name: str | None = None):
    """Load and cache the local Whisper model (prefers faster-whisper if installed)."""
    chosen = (model_name or WHISPER_MODEL).strip() or "base"
    backend = "faster" if _has_faster_whisper() else "openai"
    cache_key = (backend, chosen)

    if cache_key not in _models:
        if backend == "faster":
            import torch
            from faster_whisper import WhisperModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            threads = max(4, min(os.cpu_count() or 4, 8))
            print(f"Loading faster-whisper '{chosen}' ({device}, {compute_type})...")
            _models[cache_key] = WhisperModel(
                chosen,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
            )
        else:
            import torch
            import whisper

            if not torch.cuda.is_available():
                torch.set_num_threads(max(4, min(os.cpu_count() or 4, 8)))
            print(f"Loading Whisper model: {chosen} ...")
            _models[cache_key] = whisper.load_model(chosen)
        print("Whisper model loaded.")

    return backend, _models[cache_key]


def transcribe_chunk_whisper(
    chunk_path: str,
    model_name: str | None = None,
    language_hint: str | None = "en",
) -> str:
    """Transcribe an audio chunk locally with fast greedy decoding on CPU."""
    import torch

    backend, model = load_model(model_name)

    if backend == "faster":
        segments, _ = model.transcribe(
            chunk_path,
            beam_size=1,
            language=language_hint,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()

    use_fp16 = torch.cuda.is_available()
    kwargs = {
        "task": "transcribe",
        "fp16": use_fp16,
        "beam_size": 1,
        "best_of": 1,
        "condition_on_previous_text": False,
    }
    if language_hint:
        kwargs["language"] = language_hint

    result = model.transcribe(chunk_path, **kwargs)
    return result.get("text", "").strip()


def _send_to_sarvam(piece_path: str, max_attempts: int = 3) -> str:
    """Send one <=30s WAV file to Sarvam and return the English transcript."""
    api_key = os.getenv("SARVAM_API_KEY") or SARVAM_API_KEY
    if not api_key:
        raise RuntimeError(
            "SARVAM_API_KEY is missing in your .env file. "
            "Add SARVAM_API_KEY to transcribe Hinglish videos, or switch language to English."
        )

    headers = {"api-subscription-key": api_key}

    for attempt in range(max_attempts):
        with open(piece_path, "rb") as f:
            files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
            data = {"model": SARVAM_MODEL, "with_diarization": "false"}
            response = requests.post(
                SARVAM_STT_TRANSLATE_URL,
                headers=headers,
                files=files,
                data=data,
                timeout=120,
            )

        if response.ok:
            return response.json().get("transcript", "")

        if response.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
            delay = 2 ** (attempt + 1)
            print(f"Sarvam temporary error ({response.status_code}). Retrying in {delay}s...")
            time.sleep(delay)
            continue

        if response.status_code in (401, 403):
            raise RuntimeError(
                "Sarvam AI authentication failed (check SARVAM_API_KEY in .env)."
            )

        raise RuntimeError(
            f"Sarvam AI returned HTTP {response.status_code}: {response.text[:300]}"
        )

    return ""


def _process_sarvam_piece(piece_info: tuple[int, str, int]) -> tuple[int, str]:
    idx, piece_path, total_pieces = piece_info
    try:
        print(f"  -> Sarvam piece {idx + 1}/{total_pieces} ...")
        return idx, _send_to_sarvam(piece_path).strip()
    finally:
        if os.path.exists(piece_path):
            os.remove(piece_path)


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Sarvam sync API only accepts <=30s audio. Split this chunk into 25-second
    pieces and transcribe up to 4 pieces in parallel while preserving order.
    """
    api_key = os.getenv("SARVAM_API_KEY") or SARVAM_API_KEY
    if not api_key:
        raise RuntimeError(
            "SARVAM_API_KEY is missing in your .env file. "
            "Add SARVAM_API_KEY to transcribe Hinglish videos, or switch language to English."
        )

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    total_pieces = max(1, (len(audio) + piece_ms - 1) // piece_ms)

    piece_jobs: list[tuple[int, str, int]] = []
    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start : start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")
        piece_jobs.append((i, piece_path, total_pieces))

    ordered_results: list[str] = [""] * len(piece_jobs)
    with ThreadPoolExecutor(max_workers=SARVAM_MAX_WORKERS) as executor:
        for idx, text in executor.map(_process_sarvam_piece, piece_jobs):
            ordered_results[idx] = text

    return " ".join(part for part in ordered_results if part).strip()


def transcribe_chunk(
    chunk_path: str,
    language: str = "english",
    model_name: str | None = None,
) -> str:
    """
    Route one chunk to Whisper or Sarvam depending on language choice.
    - english  -> Whisper (local model)
    - hinglish -> Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    return transcribe_chunk_whisper(chunk_path, model_name=model_name, language_hint="en")


def transcribe_all(
    chunks: list[str],
    language: str = "english",
    progress_callback: Callable[[int, int, str], None] | None = None,
    model_name: str | None = None,
) -> str:
    """Transcribe all audio chunks and return the combined transcript."""
    if not chunks:
        raise ValueError("No audio chunks were produced from this media source.")

    parts: list[str] = []
    total = len(chunks)
    if language.lower() == "hinglish":
        engine = "Sarvam AI (parallel)"
    else:
        chosen = (model_name or WHISPER_MODEL).strip() or "base"
        engine = f"Whisper ({chosen})"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):
        msg = f"Transcribing part {i + 1} of {total} with {engine}..."
        print(msg)
        if progress_callback:
            progress_callback(i + 1, total, msg)

        text = transcribe_chunk(chunk, language=language, model_name=model_name)
        if text:
            parts.append(text.strip())

    transcript = " ".join(parts).strip()
    if not transcript:
        raise RuntimeError(
            "Transcription finished, but no spoken text was detected in the audio."
        )

    print("Transcription complete.")
    return transcript
