import os
import shutil
from pathlib import Path

import streamlit as st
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


def _sync_streamlit_secrets() -> None:
    """Copy keys (and common aliases) from Streamlit Cloud Secrets into os.environ."""
    try:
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


_sync_streamlit_secrets()

st.set_page_config(
    page_title="Nexus AI · Study Buddy",
    page_icon="🎓",
    layout="wide",
)

LANGUAGE_OPTIONS = {
    "🇺🇸 English": "english",
    "🇮🇳 Hinglish": "hinglish",
}

LEVEL_OPTIONS = {
    "🌱 Beginner": "beginner",
    "📘 Standard": "standard",
    "🏆 Exam Prep": "exam",
}

WHISPER_SPEED_OPTIONS = {
    "⚡ Fast": "tiny",
    "⚖️ Balanced": "base",
    "🎯 Accurate": "small",
}

SUGGESTED_QUESTIONS = {
    ":blue[💡 Explain simply]": "Explain the main topic of this video as if I am a complete beginner.",
    ":green[📌 Key takeaways]": "What are the 5 most important takeaways I should remember from this video?",
    ":violet[🧪 Real examples]": "What examples or analogies were used in the video to explain the concepts?",
    ":orange[🎯 Quiz me]": "Ask me one short question based on this video to test my understanding.",
}


def init_session_state() -> None:
    st.session_state.setdefault("study_result", None)
    st.session_state.setdefault("rag_chain", None)
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("flashcard_idx", 0)
    st.session_state.setdefault("flashcard_revealed", False)
    st.session_state.setdefault("quiz_checked", False)
    st.session_state.setdefault("quiz_celebrated", False)
    st.session_state.setdefault("source_label", "")


def reset_study_session() -> None:
    st.session_state.study_result = None
    st.session_state.rag_chain = None
    st.session_state.chat_messages = []
    st.session_state.flashcard_idx = 0
    st.session_state.flashcard_revealed = False
    st.session_state.quiz_checked = False
    st.session_state.quiz_celebrated = False
    st.session_state.source_label = ""
    for key in list(st.session_state.keys()):
        if key.startswith(("quiz_q_", "check_step_")):
            del st.session_state[key]


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def build_markdown_export(result: dict) -> str:
    lines = [
        f"# {result.get('title', 'Study Guide')}",
        "",
        "## Quick Overview (TL;DR)",
        result.get("tldr", ""),
        "",
        "## Study Notes",
        result.get("summary", ""),
        "",
    ]

    concepts = result.get("key_concepts", [])
    if concepts:
        lines.append("## Key Concepts & Definitions")
        for c in concepts:
            lines.append(f"- **{c['term']}**: {c['explanation']}")
        lines.append("")

    checklist = result.get("study_checklist", [])
    if checklist:
        lines.append("## Study Checklist")
        for item in checklist:
            lines.append(f"- [ ] {item}")
        lines.append("")

    flashcards = result.get("flashcards", [])
    if flashcards:
        lines.append("## Flashcards")
        for i, card in enumerate(flashcards, start=1):
            lines.append(f"### Card {i}: {card['front']}")
            lines.append(f"**Answer:** {card['back']}")
            lines.append("")

    quiz = result.get("quiz", [])
    if quiz:
        lines.append("## Practice Quiz")
        for i, q in enumerate(quiz, start=1):
            lines.append(f"**{i}. {q['question']}**")
            for opt in q["options"]:
                lines.append(f"- {opt}")
            correct_opt = q["options"][q["answer_index"]]
            lines.append(f"*Answer:* {correct_opt} — {q.get('explanation', '')}")
            lines.append("")

    return "\n".join(lines)


def _check_ffmpeg() -> bool:
    default_bin = Path(r"C:\ffmpeg\ffmpeg-2026-09-10-git-fd7c73d01e-full_build\bin\ffmpeg.exe")
    return default_bin.is_file() or shutil.which("ffmpeg") is not None


def _move_flashcard(delta: int, total: int) -> None:
    st.session_state.flashcard_idx = (st.session_state.flashcard_idx + delta) % total
    st.session_state.flashcard_revealed = False


def _toggle_flashcard() -> None:
    st.session_state.flashcard_revealed = not st.session_state.flashcard_revealed


def _reset_quiz(num_questions: int) -> None:
    st.session_state.quiz_checked = False
    st.session_state.quiz_celebrated = False
    for i in range(num_questions):
        key = f"quiz_q_{i}"
        if key in st.session_state:
            del st.session_state[key]


def _answer_tutor_question(rag_chain, prompt: str) -> str:
    from core.rag_engine import ask_question, stream_question

    try:
        return st.write_stream(stream_question(rag_chain, prompt))
    except Exception:
        answer = ask_question(rag_chain, prompt)
        st.write(answer)
        return answer


init_session_state()

# --- Sidebar: Distinct Deep-Indigo Control Panel ---
with st.sidebar:
    st.markdown("## 🎓 Study Studio")
    st.caption("Customize how your video notes, flashcards, and quiz are created.")

    selected_lang_label = st.segmented_control(
        "🗣️ Spoken language",
        options=list(LANGUAGE_OPTIONS.keys()),
        default="🇺🇸 English",
        key="ui_language",
        help="English uses local Whisper; Hinglish translates Hindi + English via Sarvam AI.",
    )
    selected_lang = LANGUAGE_OPTIONS[selected_lang_label or "🇺🇸 English"]

    selected_level_label = st.segmented_control(
        "📚 Learning level",
        options=list(LEVEL_OPTIONS.keys()),
        default="📘 Standard",
        key="ui_level",
        help="Adjusts tone and depth of your notes and study kit.",
    )
    selected_level = LEVEL_OPTIONS[selected_level_label or "📘 Standard"]

    use_yt_captions = st.toggle(
        "⚡ Instant YouTube captions",
        value=True,
        key="ui_use_captions",
        help="Fetches YouTube subtitles in ~1-2 seconds instead of spending minutes transcribing audio on CPU.",
    )

    selected_whisper_model = "base"
    if selected_lang == "english":
        whisper_speed_label = st.segmented_control(
            "🚀 Audio speed (when no captions)",
            options=list(WHISPER_SPEED_OPTIONS.keys()),
            default="⚖️ Balanced",
            key="ui_whisper_speed",
            help="Fast (tiny) is ~5-6x faster on CPU; Balanced (base) is ~3x faster; Accurate (small) is slowest.",
        )
        selected_whisper_model = WHISPER_SPEED_OPTIONS[whisper_speed_label or "⚖️ Balanced"]

    st.space("small")
    st.markdown("#### ⚡ System Status")

    has_mistral = bool(os.getenv("MISTRAL_API_KEY"))
    has_sarvam = bool(os.getenv("SARVAM_API_KEY"))
    has_ffmpeg = _check_ffmpeg()

    with st.expander("🔑 API keys", expanded=not (has_sarvam or has_mistral)):
        manual_sarvam = st.text_input(
            "Sarvam API key",
            type="password",
            key="manual_sarvam_key",
            placeholder="sk_...",
            help="Optional: paste here if not configured in Streamlit Secrets or .env.",
        )
        if manual_sarvam.strip():
            os.environ["SARVAM_API_KEY"] = manual_sarvam.strip()
            has_sarvam = True

        manual_mistral = st.text_input(
            "Mistral API key (optional)",
            type="password",
            key="manual_mistral_key",
            placeholder="...",
        )
        if manual_mistral.strip():
            os.environ["MISTRAL_API_KEY"] = manual_mistral.strip()
            has_mistral = True

    with st.container(horizontal=True):
        if has_sarvam or has_mistral:
            ai_label = "Sarvam + Mistral" if (has_sarvam and has_mistral) else ("Sarvam AI" if has_sarvam else "Mistral AI")
            st.badge(ai_label, icon=":material/check_circle:", color="green")
        else:
            st.badge("AI key missing", icon=":material/error:", color="red")

        if has_ffmpeg:
            st.badge("FFmpeg", icon=":material/check_circle:", color="green")
        else:
            st.badge("FFmpeg missing", icon=":material/warning:", color="orange")

    if selected_lang == "hinglish":
        if has_sarvam:
            st.badge("Sarvam AI ready", icon=":material/check_circle:", color="green")
        else:
            st.badge("Sarvam key missing", icon=":material/error:", color="red")

    if st.session_state.study_result is not None:
        st.space("small")
        st.button(
            "🔄 Study a new video",
            on_click=reset_study_session,
            type="primary",
            width="stretch",
        )

    st.space("small")
    st.info(
        "💡 **Study tip:** Try flipping flashcards from memory before peeking at the answer!",
    )


# --- Colorful Hero Header ---
st.title("🎓 Nexus AI · Study Buddy")
st.markdown(
    "Turn any lecture, tutorial, or YouTube video into colorful study notes, "
    "flip flashcards, a self-check quiz, and your own AI tutor.  \n"
    ":violet-badge[✨ Smart Notes] :blue-badge[🃏 Flip Flashcards] "
    ":green-badge[🎯 Practice Quiz] :orange-badge[🤖 24/7 AI Tutor]"
)


# --- Video Input Flow ---
if st.session_state.study_result is None:
    with st.container(border=True):
        st.subheader("🎬 Add your learning video")
        source_mode = st.segmented_control(
            "Choose how to load your video",
            options=["📺 YouTube link", "📁 Upload file", "💻 Local path"],
            default="📺 YouTube link",
            key="source_mode",
        )

        youtube_url = ""
        uploaded_file = None
        local_path = ""

        if source_mode == "📺 YouTube link":
            youtube_url = st.text_input(
                "🔗 Paste YouTube video URL",
                placeholder="https://www.youtube.com/watch?v=...",
                key="youtube_url_input",
            )
        elif source_mode == "📁 Upload file":
            uploaded_file = st.file_uploader(
                "📤 Upload a lecture video or audio file",
                type=["mp4", "mov", "mkv", "webm", "mp3", "wav", "m4a", "ogg"],
                key="uploaded_media_file",
                help="Supports MP4, MOV, MKV, WEBM, MP3, WAV, M4A, and OGG.",
            )
        else:
            local_path = st.text_input(
                "📂 Enter the file path on your computer",
                placeholder=r"C:\Users\Name\Videos\lecture.mp4",
                key="local_file_path_input",
            )

        with st.container(horizontal=True, vertical_alignment="center"):
            analyze_clicked = st.button(
                "✨ Build my study guide",
                type="primary",
            )
            st.caption(
                f"Active setup: :violet-background[**{selected_lang_label or '🇺🇸 English'}**] "
                f"· :blue-background[**{selected_level_label or '📘 Standard'}**]"
            )

    if analyze_clicked:
        resolved_source = ""
        temp_upload_path = ""
        label_for_ui = ""

        if source_mode == "📺 YouTube link":
            if not youtube_url.strip():
                st.error("Please paste a YouTube URL first.", icon=":material/error:")
            else:
                resolved_source = youtube_url.strip()
                label_for_ui = resolved_source
        elif source_mode == "📁 Upload file":
            if uploaded_file is None:
                st.error("Please choose a video or audio file to upload.", icon=":material/error:")
            else:
                from utils.audio_processor import save_uploaded_file

                temp_upload_path = save_uploaded_file(uploaded_file)
                resolved_source = temp_upload_path
                label_for_ui = uploaded_file.name
        else:
            if not local_path.strip():
                st.error("Please enter a local file path.", icon=":material/error:")
            else:
                resolved_source = local_path.strip()
                label_for_ui = Path(resolved_source.strip('"').strip("'")).name

        if resolved_source:
            with st.status("🚀 Creating your interactive study guide...", expanded=True) as status:
                progress_bar = st.progress(0)
                step_caption = st.empty()

                def on_progress(pct: int, message: str) -> None:
                    progress_bar.progress(min(max(pct, 0), 100))
                    step_caption.write(f"⏳ {message}")

                try:
                    from main import run_pipeline

                    result = run_pipeline(
                        resolved_source,
                        language=selected_lang,
                        level=selected_level,
                        progress_callback=on_progress,
                        use_youtube_captions=use_yt_captions,
                        whisper_model=selected_whisper_model,
                    )
                    status.update(
                        label="🎉 Your study guide is ready!",
                        state="complete",
                        expanded=False,
                    )

                    reset_study_session()
                    st.session_state.study_result = result
                    st.session_state.rag_chain = result["rag_chain"]
                    st.session_state.source_label = label_for_ui
                    st.rerun()

                except Exception as exc:
                    status.update(
                        label="❌ Could not process this video",
                        state="error",
                        expanded=True,
                    )
                    st.error(f"Something went wrong: {exc}", icon=":material/error:")
                finally:
                    if temp_upload_path:
                        from utils.audio_processor import cleanup_files

                        cleanup_files([temp_upload_path])

    # Student-friendly colorful onboarding cards
    st.space("small")
    st.subheader("🚀 What you get in every study pack")
    col1, col2, col3, col4 = st.columns(4)
    with col1.container(border=True, height="stretch"):
        st.markdown("#### :blue[📖 Easy Notes]")
        st.badge("Read & Review", color="blue")
        st.write("A quick TL;DR summary, clean bullet points, and clear definitions of tricky terms.")
    with col2.container(border=True, height="stretch"):
        st.markdown("#### :violet[🃏 Flashcards]")
        st.badge("Active Recall", color="violet")
        st.write("Interactive flip cards so you can test your memory before seeing the answer.")
    with col3.container(border=True, height="stretch"):
        st.markdown("#### :green[🎯 Mini Quiz]")
        st.badge("Instant Score", color="green")
        st.write("Multiple-choice questions with immediate explanations for every answer.")
    with col4.container(border=True, height="stretch"):
        st.markdown("#### :orange[🤖 AI Tutor]")
        st.badge("Ask Anything", color="orange")
        st.write("Chat one-on-one about any part of the video using only facts from the lesson.")


# --- Active Study Workspace ---
else:
    result = st.session_state.study_result
    rag_chain = st.session_state.rag_chain

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.header(f"🎬 {result['title']}")
        st.download_button(
            "⬇️ Download Study Guide (.md)",
            data=build_markdown_export(result),
            file_name="study_guide.md",
            mime="text/markdown",
        )

    if st.session_state.source_label:
        source_badge = (
            ":green-badge[⚡ Instant Captions]"
            if result.get("transcript_source") == "youtube_captions"
            else ":blue-badge[🎙️ Audio Transcribed]"
        )
        st.markdown(f"📌 **Source:** {st.session_state.source_label}  {source_badge}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "⏱️ Video length",
        format_duration(result.get("duration_seconds", 0)),
        border=True,
    )
    m2.metric(
        "📝 Transcript size",
        f"{result.get('word_count', 0):,} words",
        border=True,
    )
    m3.metric(
        "🃏 Flashcards",
        len(result.get("flashcards", [])),
        border=True,
    )
    m4.metric(
        "🎯 Quiz questions",
        len(result.get("quiz", [])),
        border=True,
    )

    tab_notes, tab_cards, tab_quiz, tab_chat, tab_transcript = st.tabs(
        [
            "📖 Study Notes",
            "🃏 Flashcards",
            "🎯 Practice Quiz",
            "🤖 Ask AI Tutor",
            "📝 Transcript",
        ],
        key="study_tab",
        on_change="rerun",
    )

    # --- Tab 1: Study Notes ---
    if tab_notes.open:
        with tab_notes:
            st.info(f"💡 **Big picture (TL;DR):** {result['tldr']}")

            with st.container(border=True):
                st.subheader("👩‍🏫 Teacher's topic-wise summary")
                st.markdown(result["summary"])

            concepts = result.get("key_concepts", [])
            if concepts:
                st.subheader("🧠 Key concepts & definitions")
                cols = st.columns(2)
                palette = ["blue", "violet", "green", "orange"]
                for idx, concept in enumerate(concepts):
                    badge_color = palette[idx % len(palette)]
                    with cols[idx % 2].container(border=True):
                        st.badge(f"Concept {idx + 1}", color=badge_color)
                        st.markdown(f"**{concept['term']}**")
                        st.write(concept["explanation"])

            left, right = st.columns(2)
            checklist = result.get("study_checklist", [])
            with left.container(border=True, height="stretch"):
                st.subheader("✅ Your study checklist")
                if checklist:
                    for i, step in enumerate(checklist):
                        st.checkbox(step, key=f"check_step_{i}")
                else:
                    st.caption("No checklist items generated for this video.")

            questions = result.get("open_questions_list", [])
            with right.container(border=True, height="stretch"):
                st.subheader("🔍 Questions to explore next")
                if questions:
                    for q in questions:
                        st.markdown(f"- {q}")
                else:
                    st.caption("No follow-up questions generated for this video.")

    # --- Tab 2: Flashcards ---
    if tab_cards.open:
        with tab_cards:
            flashcards = result.get("flashcards", [])
            if not flashcards:
                st.info("No flashcards were generated for this video.")
            else:
                total_cards = len(flashcards)
                idx = st.session_state.flashcard_idx % total_cards
                card = flashcards[idx]

                st.caption(
                    f"🃏 Card **{idx + 1} of {total_cards}** · Think of your answer first, then click **Flip card**!"
                )
                st.progress((idx + 1) / total_cards)

                with st.container(border=True):
                    st.badge(f"Card {idx + 1} / {total_cards}", color="violet")
                    st.markdown(f"### ❓ {card['front']}")

                    if st.session_state.flashcard_revealed:
                        st.success(f"✨ **Answer:** {card['back']}")
                    else:
                        st.caption("👀 Hidden — click Flip card below when you're ready to check.")

                with st.container(horizontal=True):
                    st.button(
                        "⬅️ Previous",
                        on_click=_move_flashcard,
                        args=(-1, total_cards),
                    )
                    st.button(
                        "🙈 Hide answer" if st.session_state.flashcard_revealed else "🔄 Flip card",
                        type="primary",
                        on_click=_toggle_flashcard,
                    )
                    st.button(
                        "Next ➡️",
                        on_click=_move_flashcard,
                        args=(1, total_cards),
                    )

                with st.expander("📋 View all flashcards at once"):
                    for i, item in enumerate(flashcards, start=1):
                        st.markdown(f"**{i}. {item['front']}**")
                        st.caption(f"Answer: {item['back']}")

    # --- Tab 3: Practice Quiz ---
    if tab_quiz.open:
        with tab_quiz:
            quiz = result.get("quiz", [])
            if not quiz:
                st.info("No practice quiz was generated for this video.")
            else:
                if st.session_state.quiz_checked:
                    correct_count = sum(
                        1
                        for i, q in enumerate(quiz)
                        if st.session_state.get(f"quiz_q_{i}") == q["options"][q["answer_index"]]
                    )
                    pct = round((correct_count / len(quiz)) * 100)
                    st.metric(
                        "🏆 Your quiz score",
                        f"{correct_count} / {len(quiz)}",
                        delta=f"{pct}% accuracy",
                        border=True,
                    )
                    if correct_count == len(quiz):
                        st.success("🌟 Perfect score! You mastered this video!")
                        if not st.session_state.quiz_celebrated:
                            st.balloons()
                            st.session_state.quiz_celebrated = True

                for i, q in enumerate(quiz):
                    with st.container(border=True):
                        st.badge(f"Question {i + 1}", color="blue")
                        st.markdown(f"**{q['question']}**")
                        chosen = st.radio(
                            f"Choose an answer for question {i + 1}",
                            options=q["options"],
                            index=None,
                            key=f"quiz_q_{i}",
                            label_visibility="collapsed",
                        )

                        if st.session_state.quiz_checked:
                            correct_option = q["options"][q["answer_index"]]
                            if chosen == correct_option:
                                st.success(f"✅ Correct! {q.get('explanation', '')}")
                            elif chosen is None:
                                st.warning(
                                    f"⏭️ Skipped. Correct answer: **{correct_option}**. {q.get('explanation', '')}"
                                )
                            else:
                                st.error(
                                    f"❌ Not quite — the correct answer is **{correct_option}**. {q.get('explanation', '')}"
                                )

                with st.container(horizontal=True):
                    if st.button("✅ Check my answers", type="primary"):
                        st.session_state.quiz_checked = True
                        st.session_state.quiz_celebrated = False
                        st.rerun()
                    st.button(
                        "🔄 Reset quiz",
                        on_click=_reset_quiz,
                        args=(len(quiz),),
                    )

    # --- Tab 4: Ask AI Tutor ---
    if tab_chat.open:
        with tab_chat:
            st.caption(
                "🤖 Ask anything about this video — your tutor answers using only what was covered in the lesson."
            )

            if not st.session_state.chat_messages:
                picked = st.pills(
                    "💬 Try a starter question",
                    options=list(SUGGESTED_QUESTIONS.keys()),
                    key="tutor_suggestions",
                )
                if picked:
                    starter_prompt = SUGGESTED_QUESTIONS[picked]
                    st.session_state.chat_messages.append({"role": "user", "content": starter_prompt})
                    with st.chat_message("user", avatar="🧑‍🎓"):
                        st.write(starter_prompt)
                    with st.chat_message("assistant", avatar="🤖"):
                        reply = _answer_tutor_question(rag_chain, starter_prompt)
                    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
                    st.rerun()

            for msg in st.session_state.chat_messages:
                avatar = "🤖" if msg["role"] == "assistant" else "🧑‍🎓"
                with st.chat_message(msg["role"], avatar=avatar):
                    st.markdown(msg["content"])

            if prompt := st.chat_input(
                "Ask your AI tutor anything about this video...",
                submit_mode="disable",
                key="tutor_chat_input",
            ):
                st.session_state.chat_messages.append({"role": "user", "content": prompt})
                with st.chat_message("user", avatar="🧑‍🎓"):
                    st.write(prompt)

                with st.chat_message("assistant", avatar="🤖"):
                    reply = _answer_tutor_question(rag_chain, prompt)
                st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    # --- Tab 5: Transcript ---
    if tab_transcript.open:
        with tab_transcript:
            transcript_text = result.get("transcript", "")
            with st.container(horizontal=True, vertical_alignment="bottom"):
                search_query = st.text_input(
                    "🔍 Search inside transcript",
                    placeholder="Type a keyword (e.g., formula, example, step)...",
                    key="transcript_search",
                )
                st.download_button(
                    "⬇️ Download Transcript (.txt)",
                    data=transcript_text,
                    file_name="transcript.txt",
                    mime="text/plain",
                )

            if search_query.strip():
                needle = search_query.strip().lower()
                sentences = [
                    s.strip()
                    for s in transcript_text.replace("\n", " ").split(". ")
                    if needle in s.lower()
                ]
                st.caption(f"🎯 Found **{len(sentences)}** matching line(s).")
                with st.container(height=400, border=True):
                    if sentences:
                        for s in sentences:
                            st.markdown(f"- {s}")
                    else:
                        st.info("No matching lines found for that keyword.")
            else:
                with st.container(height=420, border=True):
                    st.write(transcript_text)
