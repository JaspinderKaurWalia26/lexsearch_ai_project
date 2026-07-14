import pickle
import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from app.logger import setup_logger

# Default location where the serialized BM25 index (chunks + tokenized corpus) is stored
INDEX_PATH = "data/processed/bm25_index.pkl"

logger = setup_logger(__name__)

# Matches alphanumeric tokens, also allowing the section symbol since
# legal/regulatory documents often use it 
_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9§]+")


def _tokenize(text: str) -> list:
    """Lowercase the text and split it into tokens using _TOKEN_PATTERN."""
    return _TOKEN_PATTERN.findall(text.lower())


class KeywordStore:
    """Drop-in replacement for the old Elasticsearch-backed KeywordStore."""

    def __init__(self, index_path: str = INDEX_PATH):
        self.index_path = index_path
        self.chunk_ids = []
        self.documents = []       # raw chunk text, parallel to chunk_ids
        self.metadatas = []       # dicts, parallel to chunk_ids
        self._tokenized_corpus = []  # tokenized version of `documents`, used to build BM25
        self.bm25 = None
        # Try to load a previously saved index from disk on startup
        self._load_if_exists()

    # -- persistence -----------------------------------------------------

    def _load_if_exists(self):
        """Load index data from disk if a saved index file exists; otherwise start fresh."""
        index_file_path = Path(self.index_path)
        if not index_file_path.exists():
            logger.info(f"No existing BM25 index found at {self.index_path} (fresh store).")
            return
        with open(index_file_path, "rb") as f:
            data = pickle.load(f)
        # Restore all in-memory state from the pickled dict
        self.chunk_ids = data["chunk_ids"]
        self.documents = data["documents"]
        self.metadatas = data["metadatas"]
        self._tokenized_corpus = data["tokenized_corpus"]
        # Rebuild the BM25 model in memory from the restored tokenized corpus
        if self._tokenized_corpus:
            self.bm25 = BM25Okapi(self._tokenized_corpus)
        logger.info(f"Loaded BM25 index from {self.index_path} ({len(self.chunk_ids)} chunks)")

    def save(self):
        """Persist the index to disk. Call once, after all add_chunks() calls."""
        # Ensure the parent directory exists before writing the pickle file
        Path(self.index_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(
                {
                    "chunk_ids": self.chunk_ids,
                    "documents": self.documents,
                    "metadatas": self.metadatas,
                    "tokenized_corpus": self._tokenized_corpus,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info(f"Saved BM25 index -> {self.index_path} ({len(self.chunk_ids)} chunks)")

    def build(self):
        """(Re)build the BM25 index from whatever chunks have been added so far."""
        # BM25Okapi needs the full tokenized corpus at construction time,
        # so this is called once after all chunks are queued via add_chunks()
        if self._tokenized_corpus:
            self.bm25 = BM25Okapi(self._tokenized_corpus)
        logger.info(f"Built BM25 index over {len(self.chunk_ids)} chunks")

    # -- indexing ----------------------------------------------------------

    def add_chunks(self, okf_chunks):
        """
        Append chunks to the in-memory index. Does NOT rebuild BM25 or persist —
        call build() + save() once after the full ingestion run to avoid
        rebuilding the index on every single PDF (which would be O(n^2)).
        """
        for chunk in okf_chunks:
            # Keep chunk_ids, documents, metadatas, and _tokenized_corpus
            # all in sync (same index across all four lists)
            self.chunk_ids.append(chunk.chunk_id)
            self.documents.append(chunk.text)
            self.metadatas.append(
                {
                    "doc_name": chunk.doc_name,
                    "doc_type": chunk.doc_type,
                    "page_no": chunk.page_no,
                    "section_ref": chunk.section_ref,
                }
            )
            self._tokenized_corpus.append(_tokenize(chunk.text))
        logger.info(f"Queued {len(okf_chunks)} chunks for BM25 indexing "
                    f"({len(self.chunk_ids)} total so far — call build()+save() when done)")

    # -- search --------------------------------------------------------------

    def search(self, query: str, top_k=5):
        """Return up to top_k chunks ranked by BM25 score for the given query, skipping zero/negative scores."""
        # No index built yet or store is empty -> nothing to search
        if not self.bm25 or not self.chunk_ids:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        # Sort chunk indices by descending score, keep only the top_k
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]
        hits = []
        for chunk_index in ranked_indices:
            # Skip irrelevant results (BM25 score of 0 or below means no meaningful match)
            if scores[chunk_index] <= 0:
                continue
            hits.append(
                {
                    "chunk_id": self.chunk_ids[chunk_index],
                    "score": float(scores[chunk_index]),
                    "text": self.documents[chunk_index],
                    **self.metadatas[chunk_index],
                }
            )
        return hits