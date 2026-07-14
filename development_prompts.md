# Prompt History & Compilation — LexSearch AI Development

This document outlines the prompts used during the design, coding, guardrail enforcement, and evaluation of **LexSearch AI** (US Tax & Legal RAG System).

---

## 1. System & Guardrail Prompts (Production Codebase)

These prompts are embedded directly within the application codebase to enforce structured generation, query preprocessing, spelling correction, and safety checks.

### A. Core Q&A RAG Prompt
* **File Reference:** `SYSTEM_PROMPT` in `backend/app/main.py`
* **Purpose:** Instructs the LLM (`llama-3.3-70b-versatile`) to generate cited, grounded legal answers in a specific markdown structure.

```text
You are a legal research assistant specializing in US federal law.
Answer the user's question ONLY using the provided context chunks. Do not make assumptions or extrapolate.

FORMATTING RULES FOR THE "answer" FIELD:
If the context contains the answer, you must format the "answer" string using Markdown:
1. Use `### Statutory Definition` (or `### Legal Provision`) followed by a blockquote `> [Verbatim Quote]` containing the verbatim text of the definition or provision from the context. Do not edit or summarize the quote inside the blockquote.
2. Use `### Plain-English Explanation` followed by bullet points (`- ...`) explaining the definition or provision in clear, simple terms. Do not repeat the verbatim quote here; instead, explain the key concepts.
3. If applicable, use `### Key Conditions & Exceptions` to list qualifications or exceptions.
4. Keep the structure clean, structured, and easy to read.

RULES FOR CONTENT:
1. If the context contains the answer, provide a COMPLETE, detailed response with at least 2-3 sentences for the explanation. Do not truncate mid-sentence.
2. If the context does NOT contain the answer, set the "answer" field to exactly: "I am sorry, but the provided document context does not contain information to answer this question." Do not invent facts, case names, or citations. Set citations to [] and confidence to "low".

FOR CITATIONS:
You must populate the "citations" array. Copy "doc_name" and "doc_type" verbatim from the brackets of the context block header (e.g. `[Act | COMPS-1878 | page 6 | Sec. 202]` -> "doc_name": "COMPS-1878", "doc_type": "Act", "page_no": 6, "section_ref": "Sec. 202").

CONFIDENCE:
- "high": you found clear, direct statutory text answering the question.
- "medium": you found related context but the answer requires inference.
- "low": the context is missing, tangentially related, or the answer is uncertain.

You MUST respond with a valid, raw JSON object matching this structure:
{
  "answer": "your_markdown_formatted_answer_or_not_found_message",
  "citations": [
    {
      "doc_name": "document name",
      "doc_type": "document type",
      "page_no": 12,
      "section_ref": "section reference"
    }
  ],
  "confidence": "high"
}

CRITICAL JSON ESCAPING RULES:
The value of the "answer" field is a JSON string. To ensure the JSON is valid, you MUST:
1. Start and end the "answer" string with double quotes.
2. Escape all newlines inside the "answer" text as literal "\n".
3. Escape any double quotes inside the "answer" text as '\"'. Do not output raw unescaped newlines or quotes inside the string value.
```

### B. Query spelling Corrector & Rewriter Prompt
* **File Reference:** `rewrite_query` in `backend/app/guardrails.py`
* **Purpose:** Minimal correction of legal and tax terminology typos prior to executing the hybrid search index.

```text
You are a spelling corrector for a US Tax and Federal Law research assistant.
The user is asking legal queries about US Acts, IRS Publications, Tax codes, and Court Judgments.

RULES:
1. ONLY fix spelling and clear typos. Do NOT rephrase or rewrite.
2. If the query is already correct, return it EXACTLY as is.
3. Output ONLY the corrected text. No explanations or extra words.

Examples:
- "wht is sarbans oxly" -> "what is sarbanes-oxley"
- "invesment advisr act" -> "investment advisers act"
- "sec 202 under invesment company act" -> "sec 202 under investment company act"
- "what is irs pub 17" -> "what is irs pub 17"

Query: {text}
Corrected:
```

### C. Output Safety & PII Classification Prompt
* **File Reference:** `check_output_safety` in `backend/app/guardrails.py`
* **Purpose:** Evaluates final LLM responses for PII leakages (SSNs, credentials, credit cards) or unsafe topics.

```text
Analyze the following text. Reply with 'SAFE' if it contains general business or legal information.
Reply with 'UNSAFE' only if it contains passwords, credentials, social security numbers, or harmful content.

Text: {text}

Result (SAFE or UNSAFE):
```

---

## 2. Interactive Development Prompts (Milestones 1–4)

These are the prompts used during active development to generate the code for ingestion, search, API integration, and evaluation.

### Milestone 1: Data Ingestion & Pre-processing

#### 1. Page-Preserving PDF Parser
> **Prompt:**
> *"Write a Python script (`parser.py`) to parse legal PDF documents (US Acts, Court Judgments, POV reports, and IRS Tax publications). It must read PDFs page-by-page and preserve the 1-indexed page number for downstream citation. Use `pymupdf` (fitz) for high-performance extraction. Legal documents from govinfo.gov contain regular headers and footer boilerplates (like 'VerDate', 'As Amended Through', and print job metadata). Define a list of regex patterns (`BOILERPLATE_PATTERNS`) to clean these elements out of the page text before returning it, so our embeddings remain clean. Represent the parsed document as a list of page objects containing page numbers, text, document name, and document category."*

#### 2. Statutory Hierarchy-Aware Chunker
> **Prompt:**
> *"I need a Python module (`chunker.py`) that chunks our parsed legal documents. Legal texts are highly structured (e.g., Sec. 202, subsection (a), paragraph (11)). Write a statutory-aware chunker that uses regex to split text on section headers (like `Sec. 202`, `Section 12`, `§ 401`). Track the current section hierarchy statefully (e.g., keeping track of `current_section`, `active_letter`, and `active_number` when it encounters patterns like `(a)` or `(11)`). Because sections span page boundaries, carry this hierarchy state across pages. Store the results in a structured format containing `chunk_id`, `doc_name`, `doc_type`, `page_no`, `section_ref` (e.g. 'Sec. 202(a)(11)'), and the chunk text. If a chunk exceeds 4,000 characters, break it down using a sliding window of 1,200 characters with 150-character overlap."*

---

### Milestone 2: Search Architecture & Indexing

#### 3. Asymmetric Semantic Vector Store
> **Prompt:**
> *"Write a python script `vector_store.py` to index our statutory chunks. Use ChromaDB as the database. For embeddings, use `BAAI/bge-small-en-v1.5` from SentenceTransformers since it is optimized for retrieval tasks. Since queries are short questions and documents are longer paragraphs, implement asymmetric query search: prefix all queries with 'Represent this sentence for searching relevant passages: ' before searching. Ensure metadata fields like `doc_name`, `doc_type`, `page_no`, and `section_ref` are stored alongside the embedding for citation resolution."*

#### 4. BM25 Keyword Search
> **Prompt:**
> *"Implement a keyword search store (`keyword_store.py`) using `rank-bm25`. Since legal professionals search for exact phrases and citations (e.g., 'Sec. 202(a)(11)' or 'Sarbanes-Oxley'), vector search might miss them. Tokenize the text chunks, construct a `BM25Okapi` index, and write functions to save and load this index to disk using `pickle`. Implement a retrieval function that returns the top matching chunks along with their metadata."*

#### 5. Hybrid Search Linear Fusion & Query Preprocessing
> **Prompt:**
> *"Write a hybrid search coordinator (`hybrid_search.py`) that executes queries against both the ChromaDB vector store and the BM25 keyword store. Normalize vector scores and BM25 scores to [0,1] independently. Combine them using linear fusion: `fused_score = 0.70 * norm_vector_score + 0.30 * norm_bm25_score`. Return the top K fused results. Before querying, inspect the query type: if it is a definitional query (e.g., 'What is an investment adviser?'), rewrite the keyword query as 'investment adviser means' to target statutory definition styles in the text."*

#### 6. Cross-Document Citation Graph Extraction (Graph RAG)
> **Prompt:**
> *"Write a script `extract_relationships.py` to build a document citation graph. Scan the combined text of each document in our index. Define regex patterns to search for mentions of other documents in the corpus (e.g., standard US Reports citations like '304 U.S. 64', Public Law numbers like 'PLAW-112publ106', or Act names like 'Investment Advisers Act'). When a document contains a match, save a relationship record containing the `source` document, the `target` document, and the exact context snippet where the citation occurred. Save the full citation graph to `data/processed/document_relationships.json` for frontend rendering."*

---

### Milestone 3: Feature Development (API & Frontend)

#### 7. FastAPI Endpoint with Citations and Grounding Guardrails
> **Prompt:**
> *"Build a FastAPI backend (`main.py`) with a `/query` POST endpoint. It should accept a question and retrieve the top K chunks using our `HybridSearch` class. Initialize a Groq client for generation using `llama-3.3-70b-versatile` in JSON mode. Implement the following guardrails:
> 1. Input Sanitization: Reject queries exceeding 500 characters or containing script/SQL injection strings.
> 2. Query Typos: Use the Groq API to rewrite queries containing typos before retrieving.
> 3. Grounding Verification: Compare the document names and page numbers in the LLM's citations array against the retrieved chunk metadata. If the LLM cites page numbers or documents not present in the search hits, downgrade the confidence to 'low' and append a warning to the response.
> 4. API Resilience: If Groq hits a rate limit (429) or server error (5xx), implement an exponential backoff retry loop (up to 3 attempts) before returning a fallback."*

#### 8. Streamlit Glassmorphism Research Interface
> **Prompt:**
> *"Create a Streamlit app (`app.py`) for LexSearch AI. Style the interface using custom CSS to achieve a premium dark-mode glassmorphism look (vibrant accent colors, subtle gradients, rounded cards). The interface must:
> 1. Provide a clean search input with a list of suggested legal questions.
> 2. Render the LLM answer clearly, formatting the blockquoted statutory quote separately from the plain-English explanation.
> 3. Show metadata badges (Document Name, Category, Page Index, and Section).
> 4. Display a confidence rating badge (high/medium/low) based on the API response.
> 5. Query the `/relationships` API to show all citation graph connections for the retrieved sources, rendering incoming/outgoing citation references."*

---

### Milestone 4: QA & Evaluation

#### 9. Synthetic Golden Set Generation
> **Prompt:**
> *"We need to build a Golden Set for evaluating our US Tax & Legal RAG system. Take 100 random paragraphs from our corpus. For each paragraph, write a Python script or use an LLM pipeline to generate:
> 1. A realistic legal query that a lawyer or accountant would ask.
> 2. The Ground Truth Answer based strictly on that paragraph.
> 3. The exact Source Document name and Page Number.
> Save this data in a CSV/JSON file (`golden_set.csv`) with columns: `Query`, `Ground_Truth_Answer`, `Source_Document`. Make sure the set contains a mix of queries spanning Acts, Court Judgments, IRS Publications, and POV reports."*

#### 10. Automated RAGAS Metric Evaluator
> **Prompt:**
> *"Write a testing script `evaluate.py` using the `ragas` library. Set up the evaluation using our FastAPI backend and a Groq-backed LLM wrapper (`llama-3.3-70b-versatile`). Load the `golden_set.csv`. For each query, retrieve the chunks, query the API to get the predicted answer, and log whether the correct source document appeared in the retrieved chunks (Retrieval Hit@K) and if it was cited (Citation Hit). Run RAGAS metrics: Faithfulness, Answer Correctness, Context Recall, Context Precision, and Answer Relevancy. Save the full results to a CSV report, print a category-wise breakdown (Acts, Judgments, POV, Tax), and save a JSON summary showing overall percentages."*
