import io
import sys
import json
import os
import time
import requests
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

from ragas import evaluate, SingleTurnSample, EvaluationDataset
from ragas.metrics import (
    Faithfulness,
    AnswerCorrectness,
    ContextRecall,
    ContextPrecision,
    AnswerRelevancy,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

from app.hybrid_search import HybridSearch
from app.logger import setup_logger

# Force UTF-8 encoding for Windows terminals to avoid print issues with smart quotes/dashes
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

load_dotenv()

logger = setup_logger(__name__)

# -- Config -----------------------------------------------------------
API_URL = "http://localhost:8000/query"
GOLDEN_SET = (
    "data/eval/golden_set_100.csv"
    if os.path.exists("data/eval/golden_set_100.csv")
    else "data/golden_set.json"
)
OUTPUT_CSV = "data/eval/ragas_eval_report.csv"
OUTPUT_JSON = "data/eval/ragas_eval_summary.json"
TOP_K = 10    # chunks to retrieve
REQUEST_DELAY = 3     # seconds between API calls (Groq free-tier rate limit)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not set. Add it to backend/.env before running evaluation."
    )


def build_ragas_components():
    """
    Wire up Groq LLM and local HuggingFace embeddings for RAGAS evaluation.
    Using the same BGE model as the retrieval layer for consistency.
    """
    groq_llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0,          # deterministic for evaluation
    )
    evaluator_llm = LangchainLLMWrapper(groq_llm)

    # Reuse the same embedding model used in ingestion — consistent space
    hf_embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)

    return evaluator_llm, evaluator_embeddings


def load_golden_set() -> list[dict]:
    """Load golden set from CSV or JSON."""
    if GOLDEN_SET.endswith(".csv"):
        df = pd.read_csv(GOLDEN_SET)
        return df.to_dict(orient="records")
    with open(GOLDEN_SET, encoding="utf-8") as f:
        return json.load(f)


def call_api(question: str) -> tuple[str, str, list]:
    """
    Hit the FastAPI /query endpoint.
    Returns: (answer, confidence, citations)
    """
    try:
        resp = requests.post(
            API_URL,
            json={"question": question, "top_k": TOP_K},
            timeout=90,
        )
        data = resp.json()
        answer = data.get("answer", "")
        confidence = data.get("confidence", "low")
        citations = data.get("citations", [])
        if resp.status_code not in (200, 201):
            logger.warning(f"API HTTP {resp.status_code}: {answer[:120]}")
        return answer, confidence, citations
    except Exception as e:
        logger.error(f"API call failed: {e}")
        return "", "error", []


def retrieval_hit(citations: list, source_document: str) -> bool:
    """Custom Recall@K: did the correct doc appear in citations?"""
    return any(
        source_document.lower() in c.get("doc_name", "").lower()
        for c in citations
    )


def run_evaluation():
    golden = load_golden_set()
    logger.info("=" * 70)
    logger.info(f"  RAGAS EVALUATION  |  {len(golden)} questions  |  top_k={TOP_K}")
    logger.info("=" * 70)

    # Setup RAGAS components
    logger.info("Setting up RAGAS with Groq LLM + BGE embeddings...")
    evaluator_llm, evaluator_embeddings = build_ragas_components()

    # Initialize metrics — explicit LLM injection (RAGAS 0.2 pattern)
    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerCorrectness(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextRecall(llm=evaluator_llm),
        ContextPrecision(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    ]

    searcher = HybridSearch()

    samples = []   # RAGAS SingleTurnSample list
    custom_rows = []   # retrieval_hit + metadata per question

    for question_index, golden_item in enumerate(golden, 1):
        user_query = golden_item["query"]
        ground_truth = golden_item["ground_truth"]
        src_doc = golden_item["source_document"]
        category = golden_item.get("category", "General")

        logger.info(f"[{question_index:02}/{len(golden)}] [{category}] {user_query[:70]}")

        # -- Retrieval (direct, no API) -----------------------------
        hits = searcher.search(user_query, top_k=TOP_K)
        retrieved_contexts = [h["text"] for h in hits]

        # -- LLM Answer (via FastAPI) -------------------------------
        answer, confidence, citations = call_api(user_query)

        # -- Custom: Retrieval Hit ----------------------------------
        r_hit = retrieval_hit(
            [{"doc_name": h["doc_name"]} for h in hits], src_doc
        )
        cite_hit = retrieval_hit(citations, src_doc)

        logger.info(
            f"    Retrieval: {'HIT' if r_hit else 'MISS'}  |  "
            f"Citation: {'HIT' if cite_hit else 'MISS'}  |  "
            f"Conf: {confidence}"
        )
        logger.info(f"    Answer: {answer[:120]}...")

        # -- Build RAGAS sample -------------------------------------
        if answer and retrieved_contexts:
            samples.append(
                SingleTurnSample(
                    user_input=user_query,
                    response=answer,
                    retrieved_contexts=retrieved_contexts,
                    reference=ground_truth,
                )
            )
        else:
            logger.warning(f"    Skipping RAGAS for item {question_index} — empty answer or context")

        custom_rows.append({
            "query": user_query,
            "category": category,
            "source_document": src_doc,
            "ground_truth": ground_truth,
            "predicted_answer": answer,
            "confidence": confidence,
            "retrieval_hit": r_hit,
            "citation_hit": cite_hit,
        })

        # Rate limit buffer for Groq free tier
        time.sleep(REQUEST_DELAY)

    # -- Run RAGAS evaluate --------------------------------------------
    logger.info("\nRunning RAGAS metrics evaluation (this may take a few minutes)...")
    eval_dataset = EvaluationDataset(samples=samples)

    ragas_result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
    )

    # Convert RAGAS results to DataFrame
    ragas_df = ragas_result.to_pandas()

    # -- Merge custom columns with RAGAS scores ------------------------
    custom_df = pd.DataFrame(custom_rows)

    # Align: custom_rows may have skipped-empty entries
    # RAGAS df only has rows where answer was non-empty
    # We'll do a best-effort merge on query text
    ragas_df = ragas_df.rename(columns={"user_input": "query"})
    merged_df = pd.merge(custom_df, ragas_df, on="query", how="left")

    # -- Save report ---------------------------------------------------
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    merged_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    logger.info(f"Full report saved -> {OUTPUT_CSV}")

    # -- Summary -------------------------------------------------------
    total_questions = len(merged_df)
    retrieval_hit_rate = merged_df["retrieval_hit"].mean()
    citation_hit_rate = merged_df["citation_hit"].mean()
    faithfulness = merged_df["faithfulness"].mean() if "faithfulness" in merged_df else None
    correctness = merged_df["answer_correctness"].mean() if "answer_correctness" in merged_df else None
    ctx_recall = merged_df["context_recall"].mean() if "context_recall" in merged_df else None
    ctx_precision = merged_df["context_precision"].mean() if "context_precision" in merged_df else None
    relevancy = merged_df["answer_relevancy"].mean() if "answer_relevancy" in merged_df else None
    high_conf = (merged_df["confidence"] == "high").mean()

    def format_percentage(val):
        return f"{val:.0%}" if val is not None else "N/A"

    logger.info("\n" + "=" * 70)
    logger.info("  RAGAS EVALUATION SUMMARY")
    logger.info("=" * 70)
    logger.info(f"  Total Questions    : {total_questions}")
    logger.info(f"")
    logger.info(f"  ── Retrieval ──────────────────────────────────────")
    logger.info(f"  Retrieval Hit@K    : {format_percentage(retrieval_hit_rate)}   (was the correct document in the top {TOP_K}?)")
    logger.info(f"  Citation Hit       : {format_percentage(citation_hit_rate)}   (was the correct document cited?)")
    logger.info(f"")
    logger.info(f"  ── RAGAS Metrics ──────────────────────────────────")
    logger.info(f"  Faithfulness       : {format_percentage(faithfulness)}   (hallucination check)")
    logger.info(f"  Answer Correctness : {format_percentage(correctness)}   (ground truth match)")
    logger.info(f"  Context Recall     : {format_percentage(ctx_recall)}   (ground truth in context?)")
    logger.info(f"  Context Precision  : {format_percentage(ctx_precision)}   (retrieved chunks relevant?)")
    logger.info(f"  Answer Relevancy   : {format_percentage(relevancy)}   (answer question ka jawab?)")
    logger.info(f"")
    logger.info(f"  ── LLM Confidence ─────────────────────────────────")
    logger.info(f"  High Confidence    : {format_percentage(high_conf)}")
    logger.info("=" * 70)

    # Per-category breakdown
    logger.info("\n  ── By Category ────────────────────────────────────")
    for cat, category_group in merged_df.groupby("category"):
        category_faithfulness = category_group["faithfulness"].mean() if "faithfulness" in category_group else None
        logger.info(
            f"  {cat:20s}  "
            f"Recall={format_percentage(category_group['retrieval_hit'].mean())}  "
            f"Faithfulness={format_percentage(category_faithfulness)}  "
            f"Correctness={format_percentage(category_group['answer_correctness'].mean() if 'answer_correctness' in category_group else None)}"
        )

    # Save JSON summary for frontend/reporting use
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_questions": total_questions,
        "top_k": TOP_K,
        "retrieval_hit_rate": round(retrieval_hit_rate, 4) if retrieval_hit_rate is not None else None,
        "citation_hit_rate": round(citation_hit_rate, 4) if citation_hit_rate is not None else None,
        "faithfulness": round(faithfulness, 4) if faithfulness is not None else None,
        "answer_correctness": round(correctness, 4) if correctness is not None else None,
        "context_recall": round(ctx_recall, 4) if ctx_recall is not None else None,
        "context_precision": round(ctx_precision, 4) if ctx_precision is not None else None,
        "answer_relevancy": round(relevancy, 4) if relevancy is not None else None,
        "high_confidence": round(high_conf, 4),
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"\n  JSON summary saved -> {OUTPUT_JSON}")
    logger.info("=" * 70)

    return merged_df, summary


if __name__ == "__main__":
    run_evaluation()
