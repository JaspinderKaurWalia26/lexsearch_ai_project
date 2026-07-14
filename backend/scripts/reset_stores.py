import shutil
import os
from app.logger import setup_logger

logger = setup_logger(__name__)

# Paths must match the constants used in vector_store.py and keyword_store.py.
CHROMA_DB_DIR = "data/processed/chroma_db"
BM25_INDEX_PATH = "data/processed/bm25_index.pkl"


def reset_vector_store() -> None:
    """Delete the ChromaDB persistence directory if it exists."""
    if os.path.exists(CHROMA_DB_DIR):
        shutil.rmtree(CHROMA_DB_DIR)
        logger.info(f"Deleted ChromaDB directory: {CHROMA_DB_DIR}")
    else:
        logger.info("No existing ChromaDB directory found — nothing to delete.")


def reset_keyword_store() -> None:
    """Delete the persisted BM25 index file if it exists."""
    if os.path.exists(BM25_INDEX_PATH):
        os.remove(BM25_INDEX_PATH)
        logger.info(f"Deleted BM25 index: {BM25_INDEX_PATH}")
    else:
        logger.info("No existing BM25 index found — nothing to delete.")


if __name__ == "__main__":
    reset_vector_store()
    reset_keyword_store()
    logger.info("\nReset complete. Now run: python run_ingestion.py (only once)")
