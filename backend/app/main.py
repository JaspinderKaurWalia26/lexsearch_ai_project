import json
import os
import re
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from groq import Groq
from groq import RateLimitError, APIStatusError
from dotenv import load_dotenv

from app.hybrid_search import HybridSearch
from app.logger import setup_logger
from app.guardrails import validate_input, rewrite_query, check_output_safety

load_dotenv()

logger = setup_logger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    # Fail loudly at startup instead of on the first request — much easier
    # to debug on a deployment platform where you only see logs, not a REPL.
    raise RuntimeError(
        "GROQ_API_KEY is not set. Add it to your .env file locally, or as a "
        "secret/environment variable on your deployment platform."
    )

app = FastAPI(title="Legal RAG API")

# Allow the Streamlit frontend (a different origin once deployed) to call
# this API. Tighten allow_origins to your exact frontend URL in production
# if you want to lock this down.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Hybrid (BM25 + vector) search index, loaded once at startup and reused
# across requests
searcher = HybridSearch()
groq_client = Groq(api_key=GROQ_API_KEY)

# System prompt sent with every /query request — defines the answer format
# (markdown structure), citation rules, confidence levels, and strict JSON
# output/escaping requirements the LLM must follow
SYSTEM_PROMPT = """You are a legal research assistant specializing in US federal law.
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
2. Escape all newlines inside the "answer" text as literal "\\n".
3. Escape any double quotes inside the "answer" text as '\\"'. Do not output raw unescaped newlines or quotes inside the string value.
"""


class QueryRequest(BaseModel):
    question: str
    top_k: int = 10  # 5 chunks = good accuracy + lower token usage on free tier


class Citation(BaseModel):
    doc_name: str
    doc_type: str
    page_no: int
    section_ref: str = ""


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: str
    retrieved_chunks: int


def build_context(hits: list) -> str:
    """Turn retrieved search hits into the '[doc_type | doc_name | page N | section]\ntext'
    blocks that get concatenated and fed to the LLM as context."""
    context_blocks = []
    for hit in hits:
        context_blocks.append(
            f"[{hit['doc_type']} | {hit['doc_name']} | page {hit['page_no']} | {hit.get('section_ref','')}]\n{hit['text']}"
        )
    return "\n\n---\n\n".join(context_blocks)


def is_grounded(citations: list, hits: list) -> bool:
    """Guardrail: every cited doc_name+page must exist among retrieved chunks (case-insensitive and trimmed)."""
    # Build a lookup set of (doc_name, page_no) pairs that were actually retrieved,
    # so we can verify the LLM didn't cite something outside the given context
    valid_pairs = {(hit["doc_name"].strip().lower(), int(hit["page_no"])) for hit in hits}
    for citation in citations:
        cited_doc_name = str(citation.get("doc_name", "")).strip().lower()
        cited_page = citation.get("page_no")
        try:
            cited_page_no = int(cited_page) if cited_page is not None else 0
        except (ValueError, TypeError):
            cited_page_no = 0
        
        if (cited_doc_name, cited_page_no) not in valid_pairs:
            return False
    return True


def sanitize_citations(citations: list) -> list:
    """Drop citation entries that don't have the required fields/types so a
    malformed LLM response can't crash Pydantic response validation."""
    sanitized_citations = []
    for citation in citations if isinstance(citations, list) else []:
        if not isinstance(citation, dict):
            continue
        try:
            sanitized_citations.append(
                {
                    "doc_name": str(citation.get("doc_name", "")),
                    "doc_type": str(citation.get("doc_type", "")),
                    "page_no": int(citation.get("page_no", 0)),
                    "section_ref": str(citation.get("section_ref", "")),
                }
            )
        except (TypeError, ValueError):
            # Skip any citation entry whose fields can't be coerced to the expected types
            continue
    return sanitized_citations


def _normalize_unicode_punctuation(text: str) -> str:
    """Normalize unicode smart quotes and dashes to standard ASCII equivalents."""
    return (
        text.replace('"', '"')
        .replace('"', '"')
        .replace(''', "'")
        .replace(''', "'")
        .replace('—', '-')
        .replace('–', '-')
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        # Step 1: Input validation guardrail (e.g. rejects empty/malicious input)
        validated_question = validate_input(request.question)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Step 2: Spelling corrector guardrail — fixes typos before retrieval so
    # search isn't hurt by a misspelled query
    corrected_question, was_corrected = rewrite_query(validated_question, groq_client)

    # Perform hybrid search using the corrected question
    hits = searcher.search(corrected_question, top_k=request.top_k)
    context = build_context(hits)

    # Retry up to 3 times on rate-limit / transient errors
    last_error = None
    for attempt in range(3):
        try:
            completion = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Context:\n{context}\n\n"
                            f"Question: {corrected_question}\n\n"
                            "Instructions: Provide a COMPLETE, structured answer. Use the specified formatting rules (using ### headings, "
                            "a blockquote for the verbatim legal definition/provision, and bullet points for the explanation). "
                            "Do NOT repeat the verbatim quote in multiple places."
                        ),
                    },
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            break  # success — exit retry loop
        except RateLimitError as e:
            last_error = e
            wait = 20 * (attempt + 1)  # 20s, 40s, 60s back-off
            logger.warning(f"Rate limit hit (attempt {attempt+1}/3). Retrying in {wait}s...")
            time.sleep(wait)
        except APIStatusError as e:
            last_error = e
            if e.status_code >= 500:
                # Server-side error on Groq's end — worth retrying
                logger.warning(f"Groq 5xx error {e.status_code} (attempt {attempt+1}/3). Retrying...")
                time.sleep(10 * (attempt + 1))
            else:
                # 4xx that aren't rate-limits — no point retrying
                return JSONResponse(
                    status_code=e.status_code,
                    content={
                        "answer": f"Groq API error {e.status_code}: {e.message}",
                        "citations": [],
                        "confidence": "error",
                        "retrieved_chunks": len(hits),
                    },
                )
        except Exception as e:
            # Catch-all for anything unexpected (network issues, etc.) — still retried
            last_error = e
            logger.error(f"Unexpected error on attempt {attempt+1}/3: {e}")
            time.sleep(5 * (attempt + 1))
    else:
        # for/else: this runs only if the loop completed without hitting `break`,
        # i.e. all 3 retries were exhausted without success
        return JSONResponse(
            status_code=503,
            content={
                "answer": f"LLM unavailable after 3 retries: {last_error}",
                "citations": [],
                "confidence": "error",
                "retrieved_chunks": len(hits),
            },
        )

    raw_llm_response = completion.choices[0].message.content.strip()

    # Strip markdown code fences if the LLM wrapped the JSON (e.g. ```json ... ```)
    if raw_llm_response.startswith("```"):
        # Remove opening fence line (```json or ``` etc.) and closing ```
        raw_llm_response = re.sub(r'^```[a-zA-Z]*\n?', '', raw_llm_response, count=1)
        raw_llm_response = re.sub(r'\n?```$', '', raw_llm_response).strip()

    try:
        parsed_response = json.loads(raw_llm_response)
    except json.JSONDecodeError:
        # Last-resort: try to extract JSON object with regex
        # (handles cases where the LLM added stray text before/after the JSON)
        json_match = re.search(r'\{.*\}', raw_llm_response, re.DOTALL)
        if json_match:
            try:
                parsed_response = json.loads(json_match.group())
            except json.JSONDecodeError:
                # Regex found something brace-shaped, but it still isn't valid JSON —
                # give up and return a graceful fallback message
                parsed_response = {"answer": "Could not parse a valid response from the model. Please try rephrasing your question.", "citations": [], "confidence": "low"}
        else:
            # No JSON-like structure found at all in the raw response
            parsed_response = {"answer": "Could not parse a valid response from the model. Please try rephrasing your question.", "citations": [], "confidence": "low"}

    citations = sanitize_citations(parsed_response.get("citations", []))

    # Hallucination guardrail: if any citation doesn't match a retrieved chunk,
    # downgrade confidence and flag it in the answer text instead of silently trusting it
    if not is_grounded(citations, hits):
        parsed_response["confidence"] = "low"
        parsed_response["answer"] = parsed_response.get("answer", "") + (
            " (Note: one or more citations could not be verified against retrieved sources.)"
        )

    answer_text = _normalize_unicode_punctuation(parsed_response.get("answer", ""))

    # Step 3: Output safety guardrail check (final pass before returning to the user)
    safe_answer = check_output_safety(answer_text, groq_client)

    return QueryResponse(
        answer=safe_answer,
        citations=citations,
        confidence=parsed_response.get("confidence", "medium"),
        retrieved_chunks=len(hits),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/relationships")
def get_relationships():
    """
    Serve the document citation graph (built by scripts/extract_relationships.py)
    so the frontend doesn't need a local copy of data/processed/document_relationships.json.
    """
    path = Path("data/processed/document_relationships.json")
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)