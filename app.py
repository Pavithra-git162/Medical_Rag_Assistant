import os
import re
import time
from pathlib import Path

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
POSSIBLE_DB_PATHS = [BASE_DIR / "db_faiss", BASE_DIR]

DB_PATH = next(
    (
        path
        for path in POSSIBLE_DB_PATHS
        if (path / "index.faiss").is_file()
        and (path / "index.pkl").is_file()
    ),
    None,
)

if DB_PATH is None:
    st.error("FAISS database not found.")
    st.stop()

RETRIEVAL_K = 8
MAX_DISTANCE = float(os.environ.get("RAG_MAX_DISTANCE", "1.10"))
GROQ_MODEL = (
    st.secrets.get("GROQ_MODEL")
    or os.environ.get("GROQ_MODEL")
    or "openai/gpt-oss-120b"
)
MAX_CONTEXT_CHARS_PER_CHUNK = 1800
MAX_SOURCE_CHARS = 750

FALLBACK_MESSAGE = "I don't know based on the provided documents."


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Medical RAG Assistant",
    page_icon="🩺",
    layout="centered",
)

st.title("🩺 Medical RAG Assistant")


# ============================================================
# GROQ API KEY
# ============================================================

GROQ_API_KEY = (
    st.secrets.get("GROQ_API_KEY")
    or os.environ.get("GROQ_API_KEY")
)

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is not configured in Secrets.")
    st.stop()


# ============================================================
# LOAD VECTORSTORE & LLM
# ============================================================

@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(
        str(DB_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )


@st.cache_resource
def load_llm(model_name: str, api_key: str):
    return ChatGroq(
        model=model_name,
        temperature=0,
        max_tokens=800,
        groq_api_key=api_key,
    )


try:
    vectorstore = load_vectorstore()
    llm = load_llm(GROQ_MODEL, GROQ_API_KEY)
except Exception as e:
    st.error(f"Unable to load the application: {e}")
    st.stop()


# ============================================================
# TEXT & SOURCE HELPERS
# ============================================================

def clean_source_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_page_number(doc):
    page = doc.metadata.get("page", "N/A")
    try:
        return int(page)
    except Exception:
        for key in ["page_number", "page_no", "pageno"]:
            value = doc.metadata.get(key)
            try:
                return int(value)
            except Exception:
                pass
    return page


def is_useless_source(text: str) -> bool:
    if not text:
        return True
    cleaned = clean_source_text(text)
    if not cleaned or len(cleaned) < 80:
        return True
    lower = cleaned.lower().strip()
    bad_starts = (
        "resources",
        "references",
        "bibliography",
        "periodicals",
        "table of contents",
        "contents",
    )
    if any(lower.startswith(item) for item in bad_starts):
        return True
    if re.fullmatch(r"gale encyclopedia of medicine.*", lower):
        return True
    return False


def is_complete_sentence(sentence: str) -> bool:
    if not sentence:
        return False
    return bool(re.search(r'[.!?]["\')\]]*$', sentence.strip()))


def get_complete_excerpt(text: str, max_chars: int = MAX_SOURCE_CHARS) -> str:
    text = clean_source_text(text)
    if not text:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return ""
    if not is_complete_sentence(sentences[-1]):
        sentences = sentences[:-1]
    if not sentences:
        return ""

    selected = []
    current_length = 0
    for sentence in sentences:
        if not selected and sentence and sentence[0].islower():
            continue
        additional_length = len(sentence) + (1 if selected else 0)
        if current_length + additional_length <= max_chars:
            selected.append(sentence)
            current_length += additional_length
        else:
            break

    while selected and not is_complete_sentence(selected[-1]):
        selected.pop()

    return " ".join(selected).strip()


def build_page_sources(retrieved_documents):
    page_groups = {}
    for doc, distance in retrieved_documents:
        page = get_page_number(doc)
        text = clean_source_text(doc.page_content)
        if is_useless_source(text):
            continue
        page_groups.setdefault(page, []).append(
            {"doc": doc, "distance": float(distance), "text": text}
        )

    sources = []
    for page, chunks in page_groups.items():
        chunks = sorted(chunks, key=lambda x: x["distance"])
        seen_text = set()
        combined_parts = []
        for chunk in chunks:
            if chunk["text"] not in seen_text:
                seen_text.add(chunk["text"])
                combined_parts.append(chunk["text"])

        excerpt = get_complete_excerpt(" ".join(combined_parts))
        if not excerpt:
            continue

        sources.append(
            {
                "page": page,
                "text": excerpt,
                "distance": min(x["distance"] for x in chunks),
            }
        )

    def page_sort_key(source):
        try:
            return int(source["page"])
        except Exception:
            return 999999

    final_sources = []
    seen_pages = set()
    for source in sorted(sources, key=page_sort_key):
        if source["page"] not in seen_pages:
            seen_pages.add(source["page"])
            final_sources.append(source)
    return final_sources


def build_rag_context(relevant_documents) -> str:
    context_parts = []
    for i, (doc, _) in enumerate(relevant_documents, start=1):
        page = get_page_number(doc)
        text = clean_source_text(doc.page_content)
        context_parts.append(
            f"SOURCE {i}\nPAGE: {page}\n\n{text[:MAX_CONTEXT_CHARS_PER_CHUNK]}\n"
        )
    return "\n".join(context_parts)


# ============================================================
# RAG QUESTION ANSWERING
# ============================================================

def ask_question(question: str):
    try:
        results = vectorstore.similarity_search_with_score(question, k=RETRIEVAL_K)
    except Exception as e:
        print(f"FAISS retrieval error: {e}")
        return FALLBACK_MESSAGE, []

    if not results:
        return FALLBACK_MESSAGE, []

    results = sorted(results, key=lambda x: float(x[1]))
    if float(results[0][1]) > MAX_DISTANCE:
        return FALLBACK_MESSAGE, []

    relevant_docs = []
    for doc, distance in results:
        dist = float(distance)
        if dist > MAX_DISTANCE:
            continue
        if is_useless_source(clean_source_text(doc.page_content)):
            continue
        relevant_docs.append((doc, dist))

    if not relevant_docs:
        return FALLBACK_MESSAGE, []

    context = build_rag_context(relevant_docs)

    prompt = f"""You are a strict document-based question answering assistant.

Answer the user's question using ONLY the information contained in the CONTEXT.

Rules:
1. Use only the provided context.
2. Do not use outside knowledge, guess, or hallucinate.
3. If the context does not contain enough information to answer the question, output exactly: NOT_FOUND
4. Keep the answer clear and concise.
5. Do not mention source numbers or the retrieval process.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    answer = None
    last_error = None

    for attempt in range(2):
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", None)
            if isinstance(content, str) and content.strip():
                answer = content.strip()
                break
            meta = getattr(response, "response_metadata", {}) or {}
            finish_reason = meta.get("finish_reason") or meta.get("stop_reason")
            last_error = f"Empty response content from Groq (finish_reason={finish_reason})"
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            print(f"Groq attempt {attempt + 1} failed: {last_error}")
            if attempt == 0:
                time.sleep(1)

    if not answer:
        return (
            f"Unable to generate an answer right now ({last_error}). Please try again.",
            [],
        )

    normalized = answer.strip().upper().replace(".", "")
    if normalized == "NOT_FOUND" or "NOT_FOUND" in normalized:
        return FALLBACK_MESSAGE, []

    for prefix in ("ANSWER:", "Answer:", "ASSISTANT:", "Assistant:"):
        if answer.startswith(prefix):
            answer = answer[len(prefix):].strip()

    if not answer:
        return FALLBACK_MESSAGE, []

    return answer, build_page_sources(relevant_docs)


# ============================================================
# STREAMLIT CHAT UI
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📚 Sources"):
                for i, source in enumerate(message["sources"], start=1):
                    st.markdown(f"**Source {i} — Page {source['page']}**")
                    st.write(source["text"])
                    if i < len(message["sources"]):
                        st.divider()

question = st.chat_input("Ask a question...")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            answer, sources = ask_question(question)

        st.markdown(answer)

        if sources:
            with st.expander("📚 Sources"):
                for i, source in enumerate(sources, start=1):
                    st.markdown(f"**Source {i} — Page {source['page']}**")
                    st.write(source["text"])
                    if i < len(sources):
                        st.divider()

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
