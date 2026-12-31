# Streamlit AI Document Assistant

A simple Retrieval-Augmented Generation (RAG) Document Assistant built with Streamlit, Sentence Transformers, FAISS, and Groq.

## Features
- **Local Upload & Google Drive Support**: Load `.pdf`, `.docx`, `.txt`, and `.md` files from your computer or a public Google Drive file/folder link.
- **Metadata-Preserving Extraction**: Separate extractors for each format preserving filename and page numbers (for PDFs).
- **Overlapping Chunking**: Configurable chunk size and overlap with metadata attached to every chunk.
- **Hybrid Search**: Combines FAISS semantic vector search (`all-MiniLM-L6-v2`) with keyword matching.
- **Context-Grounded Answers**: Uses Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, or `qwen/qwen3.8-27b`) instructed to answer strictly from the retrieved context.
- **Source Citations**: Displays the exact filename, page number, score breakdown, and text chunk under every answer.
- **Cached Processing**: Embeds documents once per upload/change using `st.cache_resource` and `st.session_state`.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt