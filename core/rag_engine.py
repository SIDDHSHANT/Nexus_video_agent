from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from core.summarize import call_chat_llm
from core.vector_store import build_vector_store, get_retriever, load_vector_store

TUTOR_SYSTEM_PROMPT = """You are a kind, patient teacher helping a student who finds difficult topics confusing.
Answer the student's question based ONLY on the lesson transcript excerpts provided below.

Guidelines:
- Speak directly to the student in super simple, friendly language.
- Keep your answer concise (3 to 5 short sentences or quick bullet points).
- Avoid hard words; if you mention a technical term, explain it simply in brackets.
- Use an easy example from the lesson if one is available.
- If the answer is not in the video transcript, say kindly:
  "I couldn't find that in this video. Try asking about one of the topics in the summary!"

Lesson transcript excerpts:
{context}"""


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _create_rag_chain(retriever):
    def run_rag(question: str) -> str:
        docs = retriever.invoke(question)
        context = format_docs(docs)
        system = TUTOR_SYSTEM_PROMPT.format(context=context)
        return call_chat_llm(system, question, temperature=0.3, max_tokens=1800)

    return RunnablePassthrough() | RunnableLambda(run_rag)


def build_rag_chain(transcript: str):
    """Build a fresh, isolated RAG chain for the current video transcript."""
    vector_store = build_vector_store(transcript, persist=False)
    retriever = get_retriever(vector_store, k=4)
    return _create_rag_chain(retriever)


def load_rag_chain():
    """Load a RAG chain from a persisted vector store."""
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=4)
    return _create_rag_chain(retriever)


def ask_question(rag_chain, question: str) -> str:
    """Invoke the RAG chain cleanly."""
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer


def stream_question(rag_chain, question: str):
    """Yield response text smoothly for Streamlit's st.write_stream."""
    answer = ask_question(rag_chain, question)
    # Yield word-by-word chunks cleanly so st.write_stream works across both Mistral and Sarvam
    words = answer.split(" ")
    for i, w in enumerate(words):
        yield w + (" " if i < len(words) - 1 else "")
