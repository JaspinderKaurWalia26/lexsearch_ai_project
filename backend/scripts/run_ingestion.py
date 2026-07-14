import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.parser import parse_pdf, DOC_TYPE_MAP
from app.chunker import chunk_document
from app.vector_store import VectorStore
from app.keyword_store import KeywordStore
from app.logger import setup_logger
from scripts.reset_stores import reset_vector_store, reset_keyword_store

logger = setup_logger(__name__)

PROGRESS_FILE = "data/processed/ingestion_progress.json"
RAW_DATA_DIR = "data/raw"


def load_progress() -> list:
    """Load the list of already ingested relative paths from the progress file."""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_progress(progress: list) -> None:
    """Save the list of ingested relative paths to the progress file."""
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


def collect_pdf_files(root_dir: str) -> list[tuple[Path, str]]:
    """Scan the root directory for PDFs based on the DOC_TYPE_MAP subfolders."""
    root = Path(root_dir)
    pdf_files = []
    for folder, doc_type in DOC_TYPE_MAP.items():
        folder_path = root / folder
        if folder_path.exists():
            for pdf_file in folder_path.glob("*.pdf"):
                pdf_files.append((pdf_file, doc_type))
    return pdf_files


def main():
    parser = argparse.ArgumentParser(description="Ingest US Tax & Legal PDFs")
    parser.add_argument("--reset", action="store_true", help="Reset database and start from scratch")
    args = parser.parse_args()

    if args.reset:
        logger.info("Wiping databases and progress tracker...")
        reset_vector_store()
        reset_keyword_store()
        if os.path.exists(PROGRESS_FILE):
            try:
                os.remove(PROGRESS_FILE)
                logger.info(f"Deleted progress file: {PROGRESS_FILE}")
            except Exception as e:
                logger.error(f"Error deleting progress file: {e}")
        logger.info("Reset complete. Starting fresh ingestion.\n")

    # Load progress and scan files
    ingested_file_paths = load_progress()
    pdf_files = collect_pdf_files(RAW_DATA_DIR)
    
    if not pdf_files:
        logger.warning(f"No PDFs found under '{RAW_DATA_DIR}' subfolders (acts, judgements, pov, tax_docs).")
        return

    # Sort files to ensure deterministic order
    pdf_files.sort(key=lambda x: x[0].name)
    total_files = len(pdf_files)

    logger.info(f"Found {total_files} total PDF files to process.")
    logger.info(f"Already ingested: {len(ingested_file_paths)} files.")

    # Initialize stores
    vector_store = VectorStore()
    keyword_store = KeywordStore()

    successfully_indexed_count = 0
    failed_files = []

    for index, (pdf_path, doc_type) in enumerate(pdf_files, 1):
        relative_pdf_path = str(pdf_path.relative_to(RAW_DATA_DIR)).replace("\\", "/")
        pdf_filename = pdf_path.name

        if relative_pdf_path in ingested_file_paths:
            # Skip already ingested file
            successfully_indexed_count += 1
            continue

        logger.info(f"[{index}/{total_files}] Processing [{doc_type}] {relative_pdf_path}...")

        try:
            # Step 1: Parse
            doc = parse_pdf(str(pdf_path), doc_type)
            
            # Step 2: Chunk
            chunks = chunk_document(doc)
            
            if chunks:
                # Step 3: Index in Vector Store
                vector_store.add_chunks(chunks)
                
                # Step 4: Index in Keyword Store
                keyword_store.add_chunks(chunks)
                
                logger.info(f"  -> Successfully indexed {len(chunks)} chunks.")
            else:
                logger.warning("  -> No chunks generated from this document.")

            # Update progress
            ingested_file_paths.append(relative_pdf_path)
            save_progress(ingested_file_paths)
            successfully_indexed_count += 1

        except Exception as e:
            logger.error(f"  -> ERROR processing {pdf_filename}: {e}")
            failed_files.append((relative_pdf_path, str(e)))

    # Build + persist the BM25 keyword index once, after all files are processed.
    # (ChromaDB persists incrementally on every add_chunks call already, but
    # BM25Okapi needs to be built over the full corpus in one shot.)
    keyword_store.build()
    keyword_store.save()

    logger.info("\n" + "="*50)
    logger.info("INGESTION STATUS REPORT")
    logger.info("="*50)
    logger.info(f"Total PDFs found    : {total_files}")
    logger.info(f"Successfully indexed: {successfully_indexed_count}")
    logger.info(f"Failed              : {len(failed_files)}")

    if failed_files:
        logger.warning("\nFailed Files Detail:")
        for path, err in failed_files:
            logger.warning(f"  - {path}: {err}")
    logger.info("="*50)


if __name__ == "__main__":
    main()