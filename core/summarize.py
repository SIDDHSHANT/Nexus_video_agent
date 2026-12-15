import os
import time
from pathlib import Path
from typing import Callable

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Project root: video_agent/
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SARVAM_CHAT_URL = "https://api.sarvam.ai/v2/chat/completions"
SARVAM_CHAT_MODEL = os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b")

# Remember billing/auth failures in-process so we fail over immediately without spamming dead endpoints
_mistral_unavailable_reason: str | None = None

LEVEL_INSTRUCTIONS = {
    "beginner": (
        "Imagine your students are complete beginners who struggle with difficult words. "
        "Use ultra-simple everyday English, short sentences, and explain every technical term "
        "with a relatable real-life analogy."
    ),
    "standard": (
        "Imagine you are a warm, supportive teacher explaining to students who need extra clarity. "
        "Keep explanations short, crystal-clear, and jargon-free, with easy examples."
    ),
    "exam": (
        "Imagine you are a teacher preparing students who struggle to memorize long paragraphs. "
        "Give ultra-concise revision bullets, exact definitions in simple words, and easy memory tricks."
    ),
}


def get_active_llm_provider() -> str:
    """Return which LLM provider is currently available ('mistral', 'sarvam', or 'none')."""
    if os.getenv("MISTRAL_API_KEY") and _mistral_unavailable_reason is None:
        return "mistral"
    if os.getenv("SARVAM_API_KEY"):
        return "sarvam"
    return "none"


def get_llm(temperature: float = 0.3):
    """Return a configured ChatMistralAI instance (kept for compatibility)."""
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY is missing. Please add it to your project's .env file."
        )

    from langchain_mistralai import ChatMistralAI

    return ChatMistralAI(
        model="mistral-small-latest",
        api_key=api_key,
        temperature=temperature,
    )


def _is_billing_or_auth_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in (
            "401",
            "402",
            "billing",
            "subscription",
            "insufficient",
            "unauthorized",
            "invalid api key",
            "invalid_api_key",
        )
    )


def _is_transient_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("429", "rate limit", "rate_limited", "timeout", "503", "502", "504")
    )


def _call_mistral(system_prompt: str, user_prompt: str, temperature: float) -> str:
    llm = get_llm(temperature=temperature)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    for attempt in range(3):
        try:
            response = llm.invoke(messages)
            content = getattr(response, "content", "")
            return str(content).strip()
        except Exception as exc:
            if _is_billing_or_auth_error(exc):
                raise
            if not _is_transient_error(exc) or attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    return ""


def _call_sarvam_chat(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 3500,
) -> str:
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is missing in your .env file.")

    headers = {
        "Content-Type": "application/json",
        "api-subscription-key": api_key,
    }
    payload = {
        "model": SARVAM_CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max(max_tokens, 1024),
        "reasoning_effort": "none",
    }

    for attempt in range(3):
        resp = requests.post(SARVAM_CHAT_URL, headers=headers, json=payload, timeout=90)
        if resp.ok:
            data = resp.json()
            msg = data.get("choices", [{}])[0].get("message", {})
            text = (msg.get("content") or "").strip()
            if text:
                return text
            raise RuntimeError("Sarvam AI returned an empty response.")

        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(2 ** (attempt + 1))
            continue

        raise RuntimeError(f"Sarvam Chat API error {resp.status_code}: {resp.text[:300]}")

    return ""


def call_chat_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 3500,
) -> str:
    """
    Invoke Mistral first (if configured and active), automatically falling back
    to Sarvam AI (sarvam-105b) if Mistral lacks billing/subscription or fails.
    """
    global _mistral_unavailable_reason

    mistral_key = os.getenv("MISTRAL_API_KEY")
    sarvam_key = os.getenv("SARVAM_API_KEY")
    mistral_error: Exception | None = None

    if mistral_key and _mistral_unavailable_reason is None:
        try:
            return _call_mistral(system_prompt, user_prompt, temperature=temperature)
        except Exception as exc:
            mistral_error = exc
            if _is_billing_or_auth_error(exc):
                _mistral_unavailable_reason = str(exc)
                print(
                    "Mistral API unavailable (billing/auth). Switching automatically to Sarvam AI..."
                )
            elif not sarvam_key:
                raise

    if sarvam_key:
        return _call_sarvam_chat(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    if mistral_error is not None:
        raise RuntimeError(
            f"Mistral API failed ({mistral_error}) and no SARVAM_API_KEY fallback is configured."
        ) from mistral_error

    raise RuntimeError(
        "No working AI API key found. Add billing to MISTRAL_API_KEY or set SARVAM_API_KEY in .env."
    )


def invoke_with_retry(chain, inputs, max_attempts: int = 4):
    """Retry temporary API rate-limit/network failures with exponential backoff."""
    for attempt in range(max_attempts):
        try:
            return chain.invoke(inputs)
        except Exception as exc:
            if not _is_transient_error(exc) or attempt == max_attempts - 1:
                raise
            delay = 2 ** (attempt + 1)
            print(
                f"Temporary API limit reached. Retrying in {delay}s "
                f"({attempt + 1}/{max_attempts - 1})..."
            )
            time.sleep(delay)


def split_transcript(transcript: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=12000,
        chunk_overlap=400,
    )
    return splitter.split_text(transcript)


TEACHER_SUMMARY_SYSTEM = """You are a kind, patient school teacher helping students who find long lectures hard to follow.
{style_guide}

Your job is to turn the video transcript into a **short, super-easy, topic-wise summary** so even the weakest student understands immediately.

Follow this EXACT structure using clean Markdown:

### 🎯 Main Idea in 2 Lines
Write 2 very short, simple sentences explaining what this whole lesson is about.

### 📚 Topic-by-Topic Breakdown
Group the video into 3 to 6 clear numbered topics (`#### 1. Topic Name`, `#### 2. Topic Name`, ...).
Under EACH topic:
- Use 2 to 4 short, easy bullet points (bold **key words**).
- Add one tiny relatable example or memory tip starting with `> 💡 **Easy example:** ...`

### 🗺️ Simple Visual Flow Diagram
Include ONE simple Mermaid flowchart inside a ```mermaid code block showing how the main ideas or steps connect from start to finish.
Rules for the Mermaid diagram so it always renders cleanly:
- Start with `flowchart TD` or `flowchart LR`
- Keep node labels very short (3-6 words) wrapped in double quotes, e.g.:
  `A["1. Start Topic"] --> B["2. Core Idea"]`
- Do NOT put parentheses `()` or HTML tags inside node labels.

### ⭐ 3 Golden Takeaways
End with 3 short one-line takeaways every student must remember.

Keep the entire summary concise, scannable, and much shorter than the transcript. Never copy-paste raw transcript paragraphs."""


def summarize(
    transcript: str,
    level: str = "standard",
    progress_callback: Callable[[str], None] | None = None,
) -> str:
    """Summarize a video transcript into concise, teacher-style topic-wise notes + flow diagram."""
    if not transcript or not transcript.strip():
        return "No transcript available to summarize."

    style_guide = LEVEL_INSTRUCTIONS.get(level, LEVEL_INSTRUCTIONS["standard"])
    final_system = TEACHER_SUMMARY_SYSTEM.format(style_guide=style_guide)
    chunks = split_transcript(transcript)

    if len(chunks) == 1:
        if progress_callback:
            progress_callback("Teacher AI is writing your topic-wise summary & flow diagram...")
        return call_chat_llm(
            final_system,
            f"Lesson transcript:\n\n{chunks[0]}",
            temperature=0.3,
            max_tokens=4096,
        )

    map_system = (
        "You are a patient teacher. Extract only the main topics, key terms in simple words, "
        "and easy examples from this part of a lesson transcript. Be concise (bullet points only)."
    )
    chunk_summaries: list[str] = []

    for index, chunk in enumerate(chunks, start=1):
        msg = f"Distilling part {index} of {len(chunks)} into key points..."
        print(msg)
        if progress_callback:
            progress_callback(msg)

        part_summary = call_chat_llm(
            map_system,
            f"Lesson part {index}/{len(chunks)}:\n\n{chunk}",
            temperature=0.2,
            max_tokens=1800,
        )
        chunk_summaries.append(part_summary)

        if index < len(chunks):
            time.sleep(0.5)

    combined = "\n\n---\n\n".join(chunk_summaries)

    if progress_callback:
        progress_callback("Combining topics into a simple teacher guide + flow diagram...")

    return call_chat_llm(
        final_system,
        f"Combined lesson notes:\n\n{combined}",
        temperature=0.3,
        max_tokens=4096,
    )


def generate_title(transcript: str) -> str:
    """Generate a concise, clear title for the video."""
    if not transcript or not transcript.strip():
        return "Untitled Video"

    words = transcript.split()
    fallback = " ".join(words[:8]).strip(".,!?;:")

    try:
        result = call_chat_llm(
            "Generate a short, clear study title for this video. "
            "Use a maximum of 8 words. Return only the title with no quotes.",
            transcript[:2500],
            temperature=0.2,
            max_tokens=1024,
        )
        return result.strip().strip('"').strip("'") or fallback or "Untitled Video"
    except Exception as exc:
        print(f"Title generation failed: {exc}")
        return fallback or "Untitled Video"
