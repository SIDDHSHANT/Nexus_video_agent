import json
import re
from typing import Any

from core.summarize import LEVEL_INSTRUCTIONS, call_chat_llm

MAX_CONTEXT_CHARS = 12000


def _prepare_context(transcript: str, summary: str = "") -> str:
    """Create a bounded context window so long videos never overflow LLM token limits."""
    parts = []
    if summary and summary.strip():
        parts.append(f"STUDY SUMMARY:\n{summary.strip()}")
    if transcript and transcript.strip():
        remaining = max(2000, MAX_CONTEXT_CHARS - len("\n\n".join(parts)))
        excerpt = transcript.strip()[:remaining]
        parts.append(f"TRANSCRIPT EXCERPT:\n{excerpt}")
    return "\n\n".join(parts)


def _parse_json_response(raw: str) -> dict[str, Any]:
    """Extract JSON object from LLM output, handling markdown fences."""
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _normalize_study_kit(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize study kit fields with safe defaults."""
    tldr = str(data.get("tldr", "")).strip()

    raw_concepts = data.get("key_concepts", [])
    key_concepts = []
    if isinstance(raw_concepts, list):
        for item in raw_concepts:
            if isinstance(item, dict) and item.get("term") and item.get("explanation"):
                key_concepts.append({
                    "term": str(item["term"]).strip(),
                    "explanation": str(item["explanation"]).strip(),
                })

    raw_checklist = data.get("study_checklist", [])
    study_checklist = [
        str(x).strip() for x in raw_checklist if str(x).strip()
    ] if isinstance(raw_checklist, list) else []

    raw_flashcards = data.get("flashcards", [])
    flashcards = []
    if isinstance(raw_flashcards, list):
        for card in raw_flashcards:
            if isinstance(card, dict) and card.get("front") and card.get("back"):
                flashcards.append({
                    "front": str(card["front"]).strip(),
                    "back": str(card["back"]).strip(),
                })

    raw_quiz = data.get("quiz", [])
    quiz = []
    if isinstance(raw_quiz, list):
        for q in raw_quiz:
            if not isinstance(q, dict):
                continue
            options = [str(o).strip() for o in q.get("options", []) if str(o).strip()]
            question_text = str(q.get("question", "")).strip()
            if not question_text or len(options) < 2:
                continue
            try:
                ans_idx = int(q.get("answer_index", 0))
            except (TypeError, ValueError):
                ans_idx = 0
            if ans_idx < 0 or ans_idx >= len(options):
                ans_idx = 0
            quiz.append({
                "question": question_text,
                "options": options,
                "answer_index": ans_idx,
                "explanation": str(q.get("explanation", "")).strip(),
            })

    raw_questions = data.get("open_questions", [])
    open_questions = [
        str(x).strip() for x in raw_questions if str(x).strip()
    ] if isinstance(raw_questions, list) else []

    return {
        "tldr": tldr or "Review the topic-wise summary below to learn the core ideas from this lesson.",
        "key_concepts": key_concepts,
        "study_checklist": study_checklist,
        "flashcards": flashcards,
        "quiz": quiz,
        "open_questions": open_questions,
    }


def generate_study_kit(
    transcript: str,
    summary: str = "",
    level: str = "standard",
) -> dict[str, Any]:
    """
    Generate a complete student learning kit (TL;DR, key concepts, checklist,
    flashcards, quiz, and open questions) in one reliable structured LLM call.
    """
    context = _prepare_context(transcript, summary)
    if not context:
        return _normalize_study_kit({})

    style_guide = LEVEL_INSTRUCTIONS.get(level, LEVEL_INSTRUCTIONS["standard"])
    system_prompt = (
        "You are a warm, patient teacher helping students who need simple, clear explanations.\n"
        f"{style_guide}\n\n"
        "Based ONLY on the provided lesson material, return a valid JSON object (no extra prose) "
        "with these exact keys:\n"
        '1. "tldr": string — 2 very simple sentences explaining the big idea to a beginner.\n'
        '2. "key_concepts": list of 5 to 6 objects {"term": "...", "explanation": "..."} '
        "explaining key terms in short, easy words with a mini example where helpful.\n"
        '3. "study_checklist": list of 3 to 4 easy steps a student should review or practice.\n'
        '4. "flashcards": list of 6 objects {"front": "simple question or term", "back": "short clear answer"}.\n'
        '5. "quiz": list of 5 multiple-choice questions, each an object: '
        '{"question": "...", "options": ["Option A", "Option B", "Option C", "Option D"], '
        '"answer_index": 0, "explanation": "short friendly explanation why this is right"}.\n'
        '6. "open_questions": list of 3 easy curiosity questions to think about next.\n\n'
        "Return ONLY valid JSON."
    )

    try:
        raw = call_chat_llm(system_prompt, context, temperature=0.2, max_tokens=3500)
        parsed = _parse_json_response(raw)
        return _normalize_study_kit(parsed)
    except Exception as exc:
        print(f"Study kit generation failed, using fallback: {exc}")
        return _normalize_study_kit({})


def extract_action_items(transcript: str) -> str:
    context = _prepare_context(transcript)
    return call_chat_llm(
        "From the lesson transcript, extract 3-5 simple study steps. "
        "Format as a numbered list.",
        context,
        temperature=0.2,
    )


def extract_key_decisions(transcript: str) -> str:
    context = _prepare_context(transcript)
    return call_chat_llm(
        "From the lesson transcript, extract the key rules or takeaways in simple words. "
        "Format as a numbered list.",
        context,
        temperature=0.2,
    )


def extract_questions(transcript: str) -> str:
    context = _prepare_context(transcript)
    return call_chat_llm(
        "From the lesson transcript, extract 3-4 helpful follow-up questions for a student. "
        "Format as a numbered list.",
        context,
        temperature=0.2,
    )
