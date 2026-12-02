# RAG Chatbot

A simple local RAG pipeline for asking questions about a company PDF (set up here with Red Hat's 2019 Annual Report, `document/NYSE_RHT_2019.pdf`).

It extracts text from the PDF, chunks it by token count, stores embeddings locally in Qdrant, and answers questions via Groq with page citations.

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your_key_here
# Optional, defaults to openai/gpt-oss-120b
GROQ_MODEL=openai/gpt-oss-120b
```

## Usage

Run the pipeline in order:

```bash
# 1. Extract text from the PDF -> output/extracted_text.txt
python extract.py

# 2. Split into 800-token chunks (120 overlap) -> output/chunks.jsonl
python chunking.py

# 3. Embed with BAAI/bge-small-en-v1.5 and save to vector_db/
python embed_store.py

# 4. Start the chatbot (CLI or Streamlit web UI)
python chat.py
streamlit run app.py
```

If you only want to test vector retrieval without calling Groq:

```bash
python s.py
```

Type `exit` or `quit` to end a session.

## Project Files

- `extract.py` — PDF-to-text extraction using PyMuPDF
- `chunking.py` — Token-based chunking with `tiktoken` (`cl100k_base`)
- `embed_store.py` — Generates embeddings and upserts them into local Qdrant (`company_documents` collection)
- `app.py` — Streamlit web interface (auto-builds `vector_db/` from `output/chunks.jsonl` if missing)
- `chat.py` — Interactive Q&A CLI using Qdrant retrieval + Groq
- `s.py` — Interactive semantic search CLI (top 5 matching chunks)
- `document/` — Source PDF
- `output/` — Extracted text and JSONL chunks
- `vector_db/` — Local Qdrant storage
