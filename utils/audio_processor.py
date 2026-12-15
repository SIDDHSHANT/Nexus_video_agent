import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Callable

import requests
import yt_dlp
from pydub import AudioSegment

FFMPEG_BIN = r"C:\ffmpeg\ffmpeg-2026-09-10-git-fd7c73d01e-full_build\bin"


def _resolve_ffmpeg() -> str | None:
    """Return directory containing ffmpeg executable, or None if on system PATH."""
    if os.path.isdir(FFMPEG_BIN) and os.path.isfile(os.path.join(FFMPEG_BIN, "ffmpeg.exe")):
        if FFMPEG_BIN not in os.environ.get("PATH", ""):
            os.environ["PATH"] = FFMPEG_BIN + os.pathsep + os.environ.get("PATH", "")
        return FFMPEG_BIN
    found = shutil.which("ffmpeg")
    if found:
        return os.path.dirname(found)
    return None


_FFMPEG_DIR = _resolve_ffmpeg()

if _FFMPEG_DIR:
    ffmpeg_exe = os.path.join(_FFMPEG_DIR, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if os.path.isfile(ffmpeg_exe):
        AudioSegment.converter = ffmpeg_exe

DOWNLOAD_DIR = Path("downloads")
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


def ensure_ffmpeg_available() -> None:
    """Raise a friendly error if FFmpeg is missing."""
    if _resolve_ffmpeg() is None and shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found on your system. Please install FFmpeg and add it to PATH "
            "to process audio and video files."
        )


def is_url(source: str) -> bool:
    cleaned = source.strip().lower()
    return cleaned.startswith("http://") or cleaned.startswith("https://")


def _pick_english_track(caption_dict: dict) -> list[dict] | None:
    if not isinstance(caption_dict, dict):
        return None
    for key in ("en", "en-US", "en-GB", "en-IN", "en-orig"):
        if key in caption_dict and caption_dict[key]:
            return caption_dict[key]
    for key, tracks in caption_dict.items():
        if str(key).lower().startswith("en") and tracks:
            return tracks
    return None


def _parse_json3_captions(payload: str) -> str:
    data = json.loads(payload)
    segments: list[str] = []
    for event in data.get("events", []):
        segs = event.get("segs")
        if not segs:
            continue
        line = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        line = re.sub(r"\s+", " ", line)
        if line and (not segments or segments[-1] != line):
            segments.append(line)
    return " ".join(segments).strip()


def _parse_vtt_captions(payload: str) -> str:
    lines: list[str] = []
    for raw_line in payload.splitlines():
        line = raw_line.strip()
        if (
            not line
            or line == "WEBVTT"
            or line.startswith(("Kind:", "Language:", "NOTE"))
            or "-->" in line
            or line.isdigit()
        ):
            continue
        # Strip inline VTT timestamp/style tags like <00:00:01.000><c>
        cleaned = re.sub(r"<[^>]+>", "", line)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned and (not lines or lines[-1] != cleaned):
            lines.append(cleaned)
    return " ".join(lines).strip()


def fetch_youtube_captions(url: str, language: str = "english") -> dict | None:
    """
    Fetch existing YouTube subtitles/captions in ~1-2 seconds instead of
    downloading audio and running Whisper. Returns None if no suitable captions exist.
    """
    if not is_url(url):
        return None

    ydl_opts = {
        "skip_download": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if not info:
            return None

        tracks = _pick_english_track(info.get("subtitles") or {})
        if tracks is None and language.lower() == "english":
            tracks = _pick_english_track(info.get("automatic_captions") or {})
        if not tracks:
            return None

        chosen = None
        for preferred_ext in ("json3", "vtt"):
            chosen = next((t for t in tracks if t.get("ext") == preferred_ext and t.get("url")), None)
            if chosen:
                break
        if not chosen:
            return None

        resp = requests.get(chosen["url"], timeout=20)
        resp.raise_for_status()

        if chosen["ext"] == "json3":
            text = _parse_json3_captions(resp.text)
        else:
            text = _parse_vtt_captions(resp.text)

        if len(text.split()) < 15:
            return None

        return {
            "transcript": text,
            "duration_seconds": float(info.get("duration") or 0),
            "title": str(info.get("title") or "").strip(),
            "source": "youtube_captions",
        }
    except Exception as exc:
        print(f"YouTube caption fast-path unavailable, falling back to audio: {exc}")
        return None


def save_uploaded_file(uploaded_file) -> str:
    """Persist a Streamlit UploadedFile into downloads/ with a unique prefix and return its path."""
    safe_name = Path(uploaded_file.name).name
    target = DOWNLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    with open(target, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(target)


def download_youtube_audio(url: str) -> str:
    """Download audio from a YouTube URL as a 16kHz mono WAV file."""
    ensure_ffmpeg_available()
    unique_prefix = uuid.uuid4().hex[:8]
    output_template = str(DOWNLOAD_DIR / f"{unique_prefix}_%(title).80B.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "postprocessor_args": ["-ar", "16000", "-ac", "1"],
    }
    if _FFMPEG_DIR:
        ydl_opts["ffmpeg_location"] = _FFMPEG_DIR

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if not info:
            raise RuntimeError("Could not retrieve video metadata from the provided URL.")
        prepared = Path(ydl.prepare_filename(info))
        wav_path = prepared.with_suffix(".wav")

        if not wav_path.is_file():
            matches = sorted(DOWNLOAD_DIR.glob(f"{unique_prefix}_*.wav"))
            if matches:
                wav_path = matches[0]
            else:
                raise FileNotFoundError(
                    f"YouTube audio download completed, but WAV output was not found near {prepared}."
                )

    return str(wav_path)


def convert_to_wav(input_path: str) -> str:
    """Convert any local audio/video file to 16kHz mono WAV format using pydub."""
    ensure_ffmpeg_available()
    clean_path = input_path.strip().strip('"').strip("'")
    src = Path(clean_path)
    if not src.is_file():
        raise FileNotFoundError(f"Local file not found: {clean_path}")

    output_path = DOWNLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{src.stem}_16k.wav"
    audio = AudioSegment.from_file(str(src))
    if len(audio) == 0:
        raise ValueError("The provided audio/video file has zero duration.")
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(str(output_path), format="wav")
    return str(output_path)


def get_audio_duration_seconds(wav_path: str) -> float:
    """Return audio duration in seconds."""
    audio = AudioSegment.from_wav(wav_path)
    return len(audio) / 1000.0


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list[str]:
    """Split a WAV file into <= chunk_minutes segments for reliable transcription."""
    audio = AudioSegment.from_wav(wav_path)
    if len(audio) == 0:
        raise ValueError("Extracted audio is empty.")

    chunk_ms = chunk_minutes * 60 * 1000
    if len(audio) <= chunk_ms:
        return [wav_path]

    chunks: list[str] = []
    base = Path(wav_path)
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = base.with_name(f"{base.stem}_chunk_{i}.wav")
        chunk.export(str(chunk_path), format="wav")
        chunks.append(str(chunk_path))

    return chunks


def cleanup_files(paths: list[str]) -> None:
    """Best-effort cleanup of temporary audio files."""
    for p in paths:
        try:
            if p and os.path.isfile(p):
                os.remove(p)
        except OSError:
            pass


def process_input(
    source: str,
    progress_callback: Callable[[str], None] | None = None,
) -> list[str]:
    """Download or convert input media to 16kHz mono WAV chunks."""
    cleaned = source.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("Please provide a YouTube URL or local file path.")

    if is_url(cleaned):
        if progress_callback:
            progress_callback("Downloading audio from YouTube...")
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(cleaned)
    else:
        if progress_callback:
            progress_callback("Converting local media to 16kHz WAV...")
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(cleaned)

    if progress_callback:
        progress_callback("Preparing audio chunks for transcription...")
    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunk(s) created.")
    return chunks
