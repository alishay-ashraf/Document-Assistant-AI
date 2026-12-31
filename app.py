import io
import os
import re
import tempfile
from collections import Counter
from typing import Dict, List, Tuple

import faiss
import gdown
import numpy as np
import requests
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AI Document Assistant", layout="wide")

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")
MIN_RAW_SEMANTIC_SCORE = 0.25

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "what", "which", "who", "when", "where", "why", "how",
    "can", "could", "would", "should", "do", "does", "did", "this", "these",
    "those", "there", "their", "they", "them", "i", "me", "my", "you", "your",
}

NOT_FOUND_PATTERNS = (
    r"not available in the provided documents",
    r"do(?:es)? not contain (?:any )?information",
    r"not mentioned in the provided documents",
    r"no information (?:about|regarding|on|found)",
    r"cannot answer this based on",
    r"not found in the (?:provided )?(?:documents|context)",
    r"not provided in the (?:documents|context)",
)

# ---------------------------------------------------------------------------
# Cached Resources (loaded once across reruns)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_groq_client() -> Groq:
    """Initialize Groq client using Streamlit secrets."""
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except KeyError:
        st.error(
            "Missing `GROQ_API_KEY` in Streamlit secrets. "
            "Create `.streamlit/secrets.toml` and add `GROQ_API_KEY = \"your_key\"`."
        )
        st.stop()
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Document Extraction Functions
# ---------------------------------------------------------------------------
def extract_pdf(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text from a PDF file page by page."""
    pages = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "filename": filename,
                "page": i,
                "text": text.strip(),
            })
    return pages


def extract_docx(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text from a DOCX file (paragraphs and tables)."""
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    full_text = "\n".join(parts)
    if not full_text.strip():
        return []
    return [{"filename": filename, "page": None, "text": full_text}]


def extract_txt(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text from a TXT file."""
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    if not text:
        return []
    return [{"filename": filename, "page": None, "text": text}]


def extract_md(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text from a Markdown file."""
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    if not text:
        return []
    return [{"filename": filename, "page": None, "text": text}]


def extract_document(file_bytes: bytes, filename: str) -> List[Dict]:
    """Route a file to the appropriate extraction function."""
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        return extract_pdf(file_bytes, filename)
    elif lower_name.endswith(".docx"):
        return extract_docx(file_bytes, filename)
    elif lower_name.endswith(".txt"):
        return extract_txt(file_bytes, filename)
    elif lower_name.endswith(".md"):
        return extract_md(file_bytes, filename)
    return []


# ---------------------------------------------------------------------------
# Google Drive Loader
# ---------------------------------------------------------------------------
def load_from_google_drive(url: str) -> List[Tuple[str, bytes]]:
    """
    Download supported files from a public Google Drive file or folder link.
    Returns a list of (filename, file_bytes) tuples.
    """
    loaded_files: List[Tuple[str, bytes]] = []
    url = url.strip()

    if "/drive/folders/" in url or "folder" in url:
        with tempfile.TemporaryDirectory() as tmpdir:
            downloaded_paths = gdown.download_folder(
                url=url,
                output=tmpdir,
                quiet=True,
                use_cookies=False,
            )
            if not downloaded_paths:
                return []
            for path in downloaded_paths:
                if os.path.isfile(path) and path.lower().endswith(SUPPORTED_EXTENSIONS):
                    with open(path, "rb") as f:
                        loaded_files.append((os.path.basename(path), f.read()))
        return loaded_files

    file_id_match = re.search(r"(?:/d/|id=)([a-zA-Z0-9_-]+)", url)
    if not file_id_match:
        raise ValueError("Could not find a valid Google Drive file or folder ID in the URL.")

    file_id = file_id_match.group(1)
    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = gdown.download(download_url, output=tmpdir + os.sep, quiet=True, fuzzy=True)
        if not out_path or not os.path.isfile(out_path):
            raise ValueError("Failed to download file. Make sure link sharing is set to 'Anyone with the link'.")
        filename = os.path.basename(out_path)
        if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
            raise ValueError(f"Unsupported file type: {filename}")
        with open(out_path, "rb") as f:
            loaded_files.append((filename, f.read()))
    return loaded_files


# ---------------------------------------------------------------------------
# Text Chunking
# ---------------------------------------------------------------------------
def chunk_documents(
    pages: List[Dict], chunk_size: int = 800, chunk_overlap: int = 150
) -> List[Dict]:
    """Split extracted pages into overlapping character chunks while preserving metadata."""
    chunks: List[Dict] = []
    step = max(chunk_size - chunk_overlap, 1)

    for item in pages:
        text = item["text"]
        filename = item["filename"]
        page = item["page"]

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "filename": filename,
                    "page": page,
                    "text": chunk_text,
                })
            if end >= len(text):
                break
            start += step

    return chunks


# ---------------------------------------------------------------------------
# Embeddings & FAISS Vector Index
# ---------------------------------------------------------------------------
def build_vector_index(
    chunks: List[Dict], model: SentenceTransformer
) -> Tuple[np.ndarray, faiss.IndexFlatIP]:
    """Create normalized embeddings and store them in a FAISS inner-product index."""
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return embeddings, index


# ---------------------------------------------------------------------------
# Search Functions (Semantic, Keyword, Hybrid)
# ---------------------------------------------------------------------------
def semantic_search(
    query: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    total_chunks: int,
) -> Dict[int, float]:
    """Return {chunk_idx: semantic_similarity_score} using FAISS."""
    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(query_vec, total_chunks)
    return {
        int(idx): float(score)
        for idx, score in zip(indices[0], scores[0])
        if idx != -1
    }


def _tokenize_important(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [w for w in words if len(w) > 1 and w not in STOP_WORDS]


def keyword_search(query: str, chunks: List[Dict]) -> Dict[int, float]:
    """Score chunks based on matching important words from the user's question."""
    query_tokens = _tokenize_important(query)
    if not query_tokens:
        return {i: 0.0 for i in range(len(chunks))}

    query_set = set(query_tokens)
    scores: Dict[int, float] = {}
    for i, chunk in enumerate(chunks):
        chunk_tokens = _tokenize_important(chunk["text"])
        if not chunk_tokens:
            scores[i] = 0.0
            continue
        counts = Counter(chunk_tokens)
        matched_unique = sum(1 for w in query_set if counts[w] > 0)
        freq_bonus = sum(min(counts[w], 3) for w in query_set) / (3 * len(query_set))
        scores[i] = (matched_unique / len(query_set)) * 0.7 + freq_bonus * 0.3
    return scores


def _normalize_scores(score_dict: Dict[int, float]) -> Dict[int, float]:
    if not score_dict:
        return {}
    vals = list(score_dict.values())
    min_v, max_v = min(vals), max(vals)
    if max_v - min_v == 0:
        return {k: 0.0 for k in score_dict}
    return {k: (v - min_v) / (max_v - min_v) for k, v in score_dict.items()}


def hybrid_search(
    query: str,
    chunks: List[Dict],
    model: SentenceTransformer,
    index: faiss.IndexFlatIP,
    top_k: int = 5,
    alpha: float = 0.65,
    min_semantic_score: float = MIN_RAW_SEMANTIC_SCORE,
) -> List[Dict]:
    """
    Combine semantic (FAISS) and keyword search scores.
    Strictly filters out chunks below min_semantic_score so random single-word
    matches do not pull in irrelevant sources.
    """
    raw_sem_scores = semantic_search(query, model, index, len(chunks))
    raw_kw_scores = keyword_search(query, chunks)

    max_sem = max(raw_sem_scores.values(), default=0.0)
    if max_sem < min_semantic_score:
        return []

    sem_scores = _normalize_scores(raw_sem_scores)
    kw_scores = _normalize_scores(raw_kw_scores)

    combined = []
    for i, chunk in enumerate(chunks):
        raw_s = raw_sem_scores.get(i, 0.0)
        raw_k = raw_kw_scores.get(i, 0.0)
        if raw_s < min_semantic_score:
            continue
        final_score = alpha * sem_scores.get(i, 0.0) + (1 - alpha) * kw_scores.get(i, 0.0)
        combined.append({
            **chunk,
            "score": final_score,
            "semantic_score": raw_s,
            "keyword_score": raw_k,
        })

    combined.sort(key=lambda x: x["score"], reverse=True)
    return combined[:top_k]


# ---------------------------------------------------------------------------
# Groq Answer Generation
# ---------------------------------------------------------------------------
def is_answer_not_found(answer: str) -> bool:
    """Detect whether the model indicated the information is missing from context."""
    ans_lower = answer.lower()
    return any(re.search(pattern, ans_lower) for pattern in NOT_FOUND_PATTERNS)


def generate_answer(question: str, retrieved_chunks: List[Dict], model_name: str) -> str:
    """Ask Groq to answer strictly from the retrieved document context."""
    if not retrieved_chunks:
        return "The information is not available in the provided documents."

    client = get_groq_client()

    context_blocks = []
    for idx, ch in enumerate(retrieved_chunks, start=1):
        page_info = f"Page {ch['page']}" if ch["page"] is not None else "N/A"
        context_blocks.append(
            f"[Source {idx} | File: {ch['filename']} | Page: {page_info}]\n{ch['text']}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful AI Document Assistant. Answer the user's question using ONLY "
        "the provided document context below. If the answer is not present in the context, "
        "reply strictly with: 'The information is not available in the provided documents.' "
        "Be clear, concise, and accurate."
    )

    user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_completion_tokens=1024,
    )
    return completion.choices[0].message.content


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
for key, default in {
    "doc_info": [],
    "chunks": [],
    "embeddings": None,
    "faiss_index": None,
    "processed_signature": None,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def process_and_index_files(files_data: List[Tuple[str, bytes]], chunk_size: int, chunk_overlap: int):
    """Run extraction, chunking, embedding, and FAISS indexing once per unique file set."""
    all_pages: List[Dict] = []
    doc_summary: List[Dict] = []

    for filename, file_bytes in files_data:
        pages = extract_document(file_bytes, filename)
        char_count = sum(len(p["text"]) for p in pages)
        page_count = len(pages) if filename.lower().endswith(".pdf") else "N/A"
        doc_summary.append({
            "filename": filename,
            "type": os.path.splitext(filename)[1].upper().lstrip("."),
            "pages": page_count,
            "characters": char_count,
        })
        all_pages.extend(pages)

    if not all_pages:
        st.warning("No readable text could be extracted from the provided files.")
        return

    chunks = chunk_documents(all_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    model = load_embedding_model()
    embeddings, index = build_vector_index(chunks, model)

    st.session_state["doc_info"] = doc_summary
    st.session_state["chunks"] = chunks
    st.session_state["embeddings"] = embeddings
    st.session_state["faiss_index"] = index


def render_sources(sources: List[Dict], expanded: bool = True):
    """Render retrieved source chunks only when relevant sources exist."""
    if not sources:
        return
    with st.expander("Retrieved Sources", expanded=expanded):
        for i, src in enumerate(sources, start=1):
            page_label = f"Page {src['page']}" if src["page"] is not None else "N/A"
            st.markdown(
                f"**{i}. {src['filename']}** — {page_label} "
                f"*(Hybrid: {src['score']:.2f} | Semantic: {src['semantic_score']:.2f} | Keyword: {src['keyword_score']:.2f})*"
            )
            st.code(src["text"], language=None)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("AI Document Assistant")
st.caption("Upload PDF, DOCX, TXT, or MD files (or load from Google Drive) and ask questions using hybrid search + Groq.")

with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox(
        "Groq Model",
        options=[
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ],
        index=0,
    )
    chunk_size = st.slider("Chunk Size (chars)", 300, 1500, 800, 50)
    chunk_overlap = st.slider("Chunk Overlap (chars)", 50, 400, 150, 25)
    top_k = st.slider("Top Retrieved Chunks", 1, 10, 4)
    alpha = st.slider("Semantic vs. Keyword Weight", 0.0, 1.0, 0.65, 0.05)
    min_semantic_score = st.slider("Min Semantic Relevance", 0.0, 0.8, MIN_RAW_SEMANTIC_SCORE, 0.05)

    st.divider()
    st.header("Local Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    st.divider()
    st.header("Google Drive")
    drive_url = st.text_input("Paste a public Drive file or folder link")
    load_drive_btn = st.button("Load from Google Drive")

    if st.button("Clear All Documents & Chat"):
        st.session_state["doc_info"] = []
        st.session_state["chunks"] = []
        st.session_state["embeddings"] = None
        st.session_state["faiss_index"] = None
        st.session_state["processed_signature"] = None
        st.session_state["chat_history"] = []
        st.rerun()

# Collect files from local upload or Google Drive
pending_files: List[Tuple[str, bytes]] = []
source_sig = None

if uploaded_files:
    pending_files = [(f.name, f.getvalue()) for f in uploaded_files]
    source_sig = ("local", tuple((f.name, f.size) for f in uploaded_files), chunk_size, chunk_overlap)

if load_drive_btn and drive_url:
    with st.spinner("Downloading files from Google Drive..."):
        try:
            drive_files = load_from_google_drive(drive_url)
            if drive_files:
                pending_files = drive_files
                source_sig = ("drive", drive_url.strip(), chunk_size, chunk_overlap)
                st.success(f"Loaded {len(drive_files)} file(s) from Google Drive.")
            else:
                st.warning("No supported files (PDF, DOCX, TXT, MD) found at that link.")
        except Exception as e:
            st.error(f"Google Drive error: {e}")

# Process & embed only when files or chunking settings change
if pending_files and source_sig != st.session_state["processed_signature"]:
    with st.spinner("Extracting text, chunking, and creating embeddings..."):
        process_and_index_files(pending_files, chunk_size, chunk_overlap)
        st.session_state["processed_signature"] = source_sig

# Show extracted document summary
if st.session_state["doc_info"]:
    with st.expander("Extracted Document Information", expanded=True):
        st.dataframe(st.session_state["doc_info"], use_container_width=True)
        st.info(f"**Total Chunks Created:** {len(st.session_state['chunks'])}")

# Chat interface
for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []), expanded=False)

question = st.chat_input("Ask a question about your documents...")
if question:
    if not st.session_state["chunks"] or st.session_state["faiss_index"] is None:
        st.warning("Please upload a document or load one from Google Drive first.")
    else:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                model = load_embedding_model()
                retrieved = hybrid_search(
                    query=question,
                    chunks=st.session_state["chunks"],
                    model=model,
                    index=st.session_state["faiss_index"],
                    top_k=top_k,
                    alpha=alpha,
                    min_semantic_score=min_semantic_score,
                )
                try:
                    answer = generate_answer(question, retrieved, selected_model)
                except Exception as e:
                    answer = f"Error calling Groq API: {e}"

                show_sources = bool(retrieved) and not is_answer_not_found(answer)
                saved_sources = retrieved if show_sources else []

                st.markdown(answer)
                render_sources(saved_sources, expanded=True)

        st.session_state["chat_history"].append({
            "role": "assistant",
            "content": answer,
            "sources": saved_sources,
        })
