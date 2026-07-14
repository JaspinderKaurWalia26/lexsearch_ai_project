# US Tax & Legal RAG — System Architecture & Approach

This document outlines the overall system design, data flow, and retrieval/generation strategies used in the LexSearch AI application.

---

## 1. High-Level Architecture Diagram

![US Tax & Legal Hybrid RAG System Architecture](system_architecture.png)
---

## 2. Component Design & Approach

The project consists of seven distinct components cooperating to provide grounded, citation-backed legal answers.

### Component 1: Document Parser (`parser.py`)
- **Technology**: `pymupdf` (PyMuPDF).
- **Approach**: Ingests PDFs categorized by type (Acts, Judgments, POV, Tax). It cleans page text by matching regular expressions for government boilerplate header/footer notes to keep embeddings noise-free.

### Component 2: Statutory-Aware Chunker (`chunker.py`)
- **Technology**: Regular expressions and stateful traversal.
- **Approach**: Legal documents rely on statutory hierarchies (e.g. *Sec. 202(a)(11)*). The chunker statefully tracks current section headings, subsection letters, and paragraph numbers across pages, appending precise reference tags to each `OKFChunk` (Open Knowledge Format chunk).

### Component 3: Vector Store (`vector_store.py`)
- **Technology**: `chromadb` + `sentence-transformers` (`BAAI/bge-small-en-v1.5`).
- **Approach**: Documents are encoded raw. Queries are prefixed with an asymmetric search instruction (`Represent this sentence for searching relevant passages: `) for optimal semantic alignment.

### Component 4: Keyword Store (`keyword_store.py`)
- **Technology**: `rank_bm25` (BM25Okapi).
- **Approach**: Stores the in-memory term frequency index. Handles exact citations and terms (e.g. *42 U.S.C. § 1983*) that semantic embeddings sometimes miss. Persisted via `pickle`.

### Component 5: Hybrid Search & Query Preprocessing (`hybrid_search.py`)
- **Approach**: 
  1. **Query Preprocessing**: Checks the query pattern. Definitional queries (*"What is X?"*) are rewritten to phrase-match definitions (*"X means"*). Factual queries preserve target nouns.
  2. **Linear Score Fusion**: Results from Vector and Keyword stores are normalized to `[0, 1]` independently, then fused:
     $$\text{Score} = 0.70 \times \text{Vector\_Norm} + 0.30 \times \text{Keyword\_Norm}$$

### Component 6: FastAPI Q&A Engine (`main.py` & `guardrails.py`)
- **Guardrails**:
  - **Input Guard**: Rejects SQL/JavaScript injection attempts and length overrides.
  - **Spell Checker**: Typos in legal names (*"sarbans oxly"*) are rewritten using Groq.
  - **Grounding Check**: Verifies that cited document names/page numbers match the retrieved source list to prevent LLM citation hallucinations.
  - **PII / Output Safety**: Intercepts LLM outputs to block private credentials or unsafe keywords.
- **Generation**: Calls Groq API (`llama-3.3-70b-versatile`) with structural constraints requesting a structured JSON response containing Markdown answers and verified citations.

### Component 7: Streamlit Frontend (`app.py`)
- **Approach**: Provides a web interface utilizing dark-themed glassmorphism CSS. Renders confidence ratings, formatted legal quotes, stats about retrieved chunks, and citation graph relations between source materials.

---

## 3. System Data Flow

The system processes data in two main phases: the Offline Ingestion Pipeline and the Online Real-Time Query Pipeline.

### A. Offline Ingestion Pipeline (Data Structuring)
1. **File Scanning**: `run_ingestion.py` scans `data/raw/` folders (acts, judgements, pov, tax_docs).
2. **Text Extraction & Cleaning**:
   - `parser.py` extracts raw page text via PyMuPDF.
   - `clean_text()` strips govinfo boilerplate, print job meta, and footnote amendment markers.
3. **Statutory Hierarchy Tracking**:
   - `chunker.py` iterates over pages, keeping track of active headings and paragraphs (e.g. *Sec. 202*, *active letter (a)*, *active number (11)*).
   - If a segment exceeds 4,000 characters, it is broken down using a sliding window.
   - Generates unique Open Knowledge Format (`OKFChunk`) documents containing text and hierarchical section metadata.
4. **Index Population**:
   - `vector_store.py` encodes chunk texts using `BAAI/bge-small-en-v1.5` and indexes them in ChromaDB.
   - `keyword_store.py` tokenizes chunks and constructs an in-process BM25 index, which is saved as a pickle file (`bm25_index.pkl`).

### B. Online Query Execution Pipeline (Search & Answer)
1. **User Query Input**: The user enters a question in the Streamlit frontend (`app.py`), which sends a POST request to the FastAPI `/query` endpoint.
2. **Input Sanitization Guardrail**:
   - `validate_input()` in `guardrails.py` verifies the query is under 500 characters and checks for SQL/JS injection and instruction override attempts.
3. **Spelling Correction Guardrail**:
   - `rewrite_query()` determines if spelling correction is needed.
   - For queries with typos, Groq API is called to perform minimal legal term spelling corrections (e.g. *sarbans oxly* $\rightarrow$ *Sarbanes-Oxley*).
4. **Hybrid Search & Query Preprocessing**:
   - `hybrid_search.py` preprocesses the query into a keyword-friendly string:
     - Definitional queries (*"What is X?"*) are rewritten as *"<entity> means"*.
     - Factual queries strip question structures but keep core nouns.
   - `vector_store.py` queries ChromaDB with the asymmetric prefix added.
   - `keyword_store.py` queries the BM25 index.
5. **Linear Fusion**:
   - Scores from dense and sparse hits are normalized.
   - `fused_score = 0.70 * normalized_vector_score + 0.30 * normalized_keyword_score`
   - Returns the top $K$ chunks (default: 10).
6. **Prompt Assembly & LLM Generation**:
   - `build_context()` assembles hits into context block strings.
   - Calls Groq's Llama-3.3 70B model with the `SYSTEM_PROMPT` containing formatting rules (JSON format, markdown answers with blockquoted direct quotes, citations array).
7. **Grounding Guardrail Check**:
   - LLM citations are cleaned via `sanitize_citations()`.
   - `is_grounded()` verifies that the LLM's citations match the document names and page numbers of the actually retrieved chunks.
   - Unicode smart punctuation is normalized to standard ASCII.
8. **Output Safety Guardrail**:
   - `check_output_safety()` checks if the response leaks PII or sensitive keys.
   - Groq classifies the final output text as `SAFE` or `UNSAFE`.
9. **UI Rendering**:
   - Streamlit receives the response, parses the markdown, displays the confidence rating badge, and queries the citation graph relationships (`get_relationships()`) to overlay incoming/outgoing connections.
