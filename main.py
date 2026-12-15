import os
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

_SECRET_ALIASES = {
    "MISTRAL_API_KEY": "MISTRAL_API_KEY",
    "MISTRAL": "MISTRAL_API_KEY",
    "MISTRAL_KEY": "MISTRAL_API_KEY",
    "SARVAM_API_KEY": "SARVAM_API_KEY",
    "SARVAM": "SARVAM_API_KEY",
    "SARVAM_KEY": "SARVAM_API_KEY",
    "WHISPER_MODEL": "WHISPER_MODEL",
    "SARVAM_STT_MODEL": "SARVAM_STT_MODEL",
    "SARVAM_CHAT_MODEL": "SARVAM_CHAT_MODEL",
}


def sync_streamlit_secrets() -> None:
    """Load keys from Streamlit Secrets (including common aliases/sections) into os.environ."""
    try:
        import streamlit as st

        def _walk(mapping) -> None:
            for raw_key, value in mapping.items():
                if isinstance(value, dict) or hasattr(value, "items"):
                    _walk(value)
                    continue
                target = _SECRET_ALIASES.get(str(raw_key).strip().upper())
                if target and value is not None:
                    cleaned = str(value).strip().strip('"').strip("'")
                    if cleaned and not os.getenv(target):
                        os.environ[target] = cleaned

        _walk(st.secrets)
    except Exception:
        pass


def _validate_api_keys(language: str, might_need_sarvam: bool = True) -> None:
    sync_streamlit_secrets()
    if not os.getenv("MISTRAL_API_KEY") and not os.getenv("SARVAM_API_KEY"):
        raise RuntimeError(
            "No AI API key found. Add SARVAM_API_KEY (or MISTRAL_API_KEY) in "
            "Streamlit Cloud Secrets, your .env file, or the sidebar 'API keys' box."
        )
    if might_need_sarvam and language.lower() == "hinglish" and not os.getenv("SARVAM_API_KEY"):
        raise RuntimeError(
            "SARVAM_API_KEY is missing. Add it in Streamlit Secrets, .env, or the sidebar "
            "'API keys' box to transcribe Hinglish videos (or switch language to English)."
        )


def _format_bullets(items: list[str], empty_msg: str) -> str:
    if not items:
        return empty_msg
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1))


def _format_concepts(concepts: list[dict]) -> str:
    if not concepts:
        return "No key concepts extracted."
    return "\n".join(
        f"{i}. **{c['term']}**: {c['explanation']}"
        for i, c in enumerate(concepts, start=1)
    )


def run_pipeline(
    source: str,
    language: str = "english",
    level: str = "standard",
    progress_callback: Callable[[int, str], None] | None = None,
    cleanup_audio: bool = True,
    use_youtube_captions: bool = True,
    whisper_model: str | None = None,
) -> dict:
    """
    End-to-end video learning pipeline:
    1. For YouTube links, try instant captions first (takes ~1-2s) when enabled
    2. Otherwise download/convert to 16kHz mono WAV and transcribe (optimized Whisper / parallel Sarvam)
    3. Generate title, study summary, and interactive study kit (concepts, flashcards, quiz)
    4. Build an isolated RAG chain for the AI Study Tutor
    """
    from core.extractor import generate_study_kit
    from core.rag_engine import build_rag_chain
    from core.summarize import generate_title, summarize
    from core.transcriber import transcribe_all
    from utils.audio_processor import (
        cleanup_files,
        fetch_youtube_captions,
        get_audio_duration_seconds,
        is_url,
        process_input,
    )

    def notify(pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    _validate_api_keys(language, might_need_sarvam=not (use_youtube_captions and is_url(source)))

    print("Starting Nexus AI Study Pipeline...")
    transcript = ""
    duration_seconds = 0.0
    yt_title = ""
    transcript_source = "audio"

    if use_youtube_captions and is_url(source):
        notify(10, "Checking for instant YouTube captions...")
        caption_data = fetch_youtube_captions(source, language=language)
        if caption_data:
            transcript = caption_data["transcript"]
            duration_seconds = caption_data["duration_seconds"]
            yt_title = caption_data["title"]
            transcript_source = "youtube_captions"
            notify(55, "Instant YouTube captions loaded! Skipping slow audio download.")

    if not transcript:
        _validate_api_keys(language, might_need_sarvam=True)
        notify(8, "Preparing audio from video source...")
        chunks: list[str] = []
        try:
            chunks = process_input(
                source,
                progress_callback=lambda msg: notify(15, msg),
            )
            duration_seconds = sum(get_audio_duration_seconds(c) for c in chunks)

            def on_chunk(idx: int, total: int, msg: str) -> None:
                pct = 22 + int((idx / max(total, 1)) * 33)
                notify(pct, msg)

            transcript = transcribe_all(
                chunks,
                language=language,
                progress_callback=on_chunk,
                model_name=whisper_model,
            )
            print(f"Raw transcription (first 300 chars): {transcript[:300]}")
        finally:
            if cleanup_audio and chunks:
                parents = {
                    str(Path(c).with_name(Path(c).name.split("_chunk_")[0] + ".wav"))
                    for c in chunks
                    if "_chunk_" in c
                }
                cleanup_files(chunks + list(parents))

    notify(62, "Creating a clear title and structured study notes...")
    title = yt_title or generate_title(transcript)
    summary = summarize(
        transcript,
        level=level,
        progress_callback=lambda msg: notify(72, msg),
    )

    notify(82, "Generating key concepts, flashcards, and practice quiz...")
    study_kit = generate_study_kit(transcript, summary=summary, level=level)

    notify(93, "Setting up your AI Study Tutor...")
    rag_chain = build_rag_chain(transcript)

    notify(100, "Your study workspace is ready!")

    return {
        "title": title,
        "transcript": transcript,
        "transcript_source": transcript_source,
        "summary": summary,
        "tldr": study_kit["tldr"],
        "key_concepts": study_kit["key_concepts"],
        "study_checklist": study_kit["study_checklist"],
        "flashcards": study_kit["flashcards"],
        "quiz": study_kit["quiz"],
        "open_questions_list": study_kit["open_questions"],
        "action_items": _format_bullets(
            study_kit["study_checklist"], "No study checklist items generated."
        ),
        "key_decisions": _format_concepts(study_kit["key_concepts"]),
        "open_questions": _format_bullets(
            study_kit["open_questions"], "No open questions found."
        ),
        "rag_chain": rag_chain,
        "duration_seconds": duration_seconds,
        "word_count": len(transcript.split()),
        "language": language,
        "level": level,
    }


if __name__ == "__main__":
    from core.rag_engine import ask_question

    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip() or "english"
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nTL;DR:\n{result['tldr']}")
    print(f"\nStudy Notes:\n{result['summary']}")
    print(f"\nKey Concepts:\n{result['key_decisions']}")
    print(f"\nStudy Checklist:\n{result['action_items']}")
    print(f"\nQuestions to Explore:\n{result['open_questions']}")
    print("=" * 60)

    print("\nChat with your AI Study Tutor (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\nTutor: {answer}\n")
