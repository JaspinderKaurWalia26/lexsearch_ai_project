# ⚖️ LexSearch AI — US Tax & Legal RAG System

> **Retrieval-Augmented Generation** over US Acts, Court Judgments, CRS Legal Reports & IRS Tax Publications.  
> Hybrid Semantic + Keyword search with grounded, cited answers powered by **Groq (LLaMA 3.3 70B)**.

---

## 🎯 Deliverables & Submission Dashboard

Here are the links to all the required submission components for this project assignment:

| Deliverable | Link / Resource | Description |
| :--- | :--- | :--- |
| **🚀 Deployed Application** | [lexsearchaiproject.streamlit.app](https://lexsearchaiproject.streamlit.app/) | Deployed UI of the legal search and Q&A system |
| **📁 GitHub Repository** | [github.com/JaspinderKaurWalia26/lexsearch_ai_project](https://github.com/JaspinderKaurWalia26/lexsearch_ai_project) | Checked-in project source code (excluding credentials/secrets) |
| **⚙️ Development Prompts** | [development_prompts.md](development_prompts.md) | Compiled list of prompts used during coding and guardrail enforcement |
| **📊 Golden Set** | [golden_set.csv](golden_set.csv) | 100 evaluation queries + expected ground truth answers |
| **📐 Architecture Diagram** | [system_architecture.png](system_architecture.png) | High-level architectural flowchart of the RAG pipeline |
| **📝 Approach Document** | [architecture_document.md](architecture_document.md) | Summary of design choices, statutory chunking, and search logic |

---

## 📸 Overview

LexSearch AI is a full-stack RAG (Retrieval-Augmented Generation) application that lets you ask plain-English questions over a corpus of US federal legal and tax documents. It combines:

- **Vector search** (ChromaDB + Sentence Transformers) for semantic understanding
- **BM25 keyword search** for exact legal term matching
- **Hybrid fusion** (70% vector + 30% BM25) for best-of-both retrieval
- **Groq LLaMA 3.3 70B** for structured, cited answer generation
- **Guardrails** for input validation, query rewriting, hallucination checks & output safety

---

## 🖼️ Screenshots

> **Query used:** *"What are the income limits for contributing to a Roth IRA?"*

### Search Interface & Statutory Definition
![LexSearch AI - Search UI and Statutory Definition](screenshots/search_ui.png)

### Plain-English Explanation & Retrieved Chunks
![LexSearch AI - Plain English Answer](screenshots/answer_result.png)

### Legal Citations & Citation Graph Connections
![LexSearch AI - Citations](screenshots/citations.png)

---

## 📁 Project Structure

```
us_tax_legal_rag/
│
├── backend/                        # FastAPI backend
│   ├── app/
│   │   ├── main.py                 # FastAPI app, /query & /health endpoints
│   │   ├── hybrid_search.py        # Hybrid retriever (vector + BM25 fusion)
│   │   ├── vector_store.py         # ChromaDB vector search
│   │   ├── keyword_store.py        # BM25 keyword search (rank-bm25)
│   │   ├── chunker.py              # Semantic text chunking
│   │   ├── parser.py               # PDF parsing (PyMuPDF + pdfplumber)
│   │   ├── guardrails.py           # Input validation, query rewriting, output safety
│   │   └── logger.py               # Structured logging
│   │
│   ├── scripts/
│   │   ├── run_ingestion.py        # Ingest PDFs → parse → chunk → index
│   │   ├── extract_relationships.py # Build document citation graph
│   │   └── reset_stores.py         # Wipe vector + keyword stores
│   │
│   ├── data/
│   │   └── processed/              # Processed chunks + document_relationships.json
│   │
│   ├── logs/                       # Application logs
│   ├── .env                        # Environment variables (GROQ_API_KEY)
│   └── requirements.txt
│
└── frontend/                       # Streamlit frontend
    ├── app.py                      # LexSearch AI UI
    └── requirements.txt
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **LLM** | Groq — LLaMA 3.3 70B Versatile |
| **Embeddings** | Sentence Transformers (HuggingFace) |
| **Vector DB** | ChromaDB |
| **Keyword Search** | rank-bm25 |
| **Backend API** | FastAPI + Uvicorn |
| **Frontend** | Streamlit |
| **PDF Parsing** | PyMuPDF + pdfplumber |
| **Orchestration** | LangChain + LangChain-Community |
| **Evaluation** | RAGAS + datasets |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- A [Groq API Key](https://console.groq.com) (free tier available)

---

### 1. Clone the Repository

```bash
git clone https://github.com/JaspinderKaurWalia26/lexsearch_ai_project.git
cd lexsearch_ai_project
```

---

### 2. Backend Setup

```bash
cd backend

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate      # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

**Configure environment variables:**

```bash
# Create .env file in backend/
echo GROQ_API_KEY=your_groq_api_key_here > .env
```

---

### 3. Ingest Documents

Place your PDF files in `backend/data/raw/` and run:

```bash
cd backend
python -m scripts.run_ingestion
```

This will:
1. Parse all PDFs using PyMuPDF + pdfplumber
2. Chunk text semantically
3. Generate embeddings and index into ChromaDB
4. Build the BM25 keyword index

To also build the citation relationship graph:

```bash
python -m scripts.extract_relationships
```

---

### 4. Start the Backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

API will be live at: `http://localhost:8000`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/query` | POST | Ask a legal question |
| `/health` | GET | Health check |
| `/relationships` | GET | Citation graph data |

---

### 5. Start the Frontend

```bash
cd frontend

# Activate venv
python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Frontend will be live at: `http://localhost:8501`

---

## 🔍 How Hybrid Search Works

The retriever combines two search strategies:

```python
# Score normalization + linear blend
combined_score = 0.70 * (vector_score / vec_max) + 0.30 * (bm25_score / kw_max)
```

| Strategy | Weight | Best For |
|----------|--------|----------|
| **Vector (ChromaDB)** | 70% | Semantic/conceptual queries |
| **BM25 Keyword** | 30% | Exact legal terms (§, section refs) |

**Smart Query Rewriting:**
- `"What is an investment adviser?"` → BM25 query becomes `"investment adviser means"` (targets statutory definitions)
- `"What is the short title of SOX?"` → BM25 query becomes `"short title of Sarbanes-Oxley"` (targets headings)

---

## 🛡️ Guardrails

| Guardrail | Description |
|-----------|-------------|
| **Input Validation** | Rejects empty, too-long, or abusive inputs |
| **Query Rewriting** | Spelling correction via Groq before retrieval |
| **Hallucination Check** | Every citation is verified against retrieved chunks |
| **Output Safety** | Final answer is checked before returning to user |

---

## 💬 Example Questions

```
What is the short title of the Sarbanes-Oxley Act?
What does the Securities Exchange Act of 1934 regulate?
What is the definition of an investment adviser?
What are the main provisions of the Dodd-Frank Act?
What does Title II of the Civil Rights Act of 1964 prohibit?
What is IRS Publication 17 about?
What is the definition of a record under the Privacy Act?
```

---

## 📊 Supported Document Types

| Type | Color | Examples |
|------|-------|---------|
| 📗 **Acts** | Indigo | Sarbanes-Oxley, Dodd-Frank, Civil Rights Act |
| ⚖️ **Court Judgments** | Green | Federal court opinions |
| 📋 **POV Reports** | Orange | CRS Legal Research Reports |
| 💰 **Tax Documents** | Yellow | IRS Publications (Pub 17, etc.) |

---

## 🔄 Reset Stores

To wipe all indexed data and start fresh:

```bash
cd backend
python -m scripts.reset_stores
```

---

## 📝 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | ✅ Yes | Your Groq API key |
| `BACKEND_API_URL` | ❌ Optional | Override backend URL (for deployment) |

