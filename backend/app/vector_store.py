import chromadb
from sentence_transformers import SentenceTransformer

from app.logger import setup_logger

logger = setup_logger(__name__)

EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # good accuracy/speed tradeoff, swap freely

# BGE models use an asymmetric query/document instruction prefix.
# Queries need this prefix; documents are indexed raw.
# See: https://huggingface.co/BAAI/bge-small-en-v1.5
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class VectorStore:
    def __init__(self, persist_dir="data/processed/chroma_db", collection_name="legal_docs"):
        # PersistentClient writes the vector DB to disk so it survives restarts
        self.client = chromadb.PersistentClient(path=persist_dir)
        # Reuses the collection if it already exists, otherwise creates it
        self.collection = self.client.get_or_create_collection(collection_name)
        # Loaded once per VectorStore instance and reused for all embed calls
        self.embedder = SentenceTransformer(EMBED_MODEL)

    def add_chunks(self, okf_chunks, batch_size=64):
        # Process in batches instead of all at once, to keep memory usage
        # bounded when embedding large corpora
        for i in range(0, len(okf_chunks), batch_size):
            batch = okf_chunks[i:i + batch_size]

            # Index raw text (no metadata prefix) — BGE asymmetric search
            # adds context via the query prefix instead.
            raw_texts = [chunk.text for chunk in batch]
            embeddings = self.embedder.encode(raw_texts, show_progress_bar=False).tolist()

            self.collection.add(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=embeddings,
                documents=[chunk.text for chunk in batch],
                metadatas=[
                    {
                        "doc_name": chunk.doc_name,
                        "doc_type": chunk.doc_type,
                        "page_no": chunk.page_no,
                        "section_ref": chunk.section_ref,
                    }
                    for chunk in batch
                ],
            )
        logger.info(f"Indexed {len(okf_chunks)} chunks into vector store")

    def search(self, query: str, top_k=5):
        # Prepend BGE query instruction prefix for asymmetric retrieval
        instructed_query = BGE_QUERY_PREFIX + query
        query_embedding = self.embedder.encode([instructed_query]).tolist()
        results = self.collection.query(query_embeddings=query_embedding, n_results=top_k)

        hits = []
        # Chroma returns each result field as a list-of-lists (one outer list
        # per query embedding) — since we only pass one query, we index [0]
        # into each field and zip them together row-by-row
        for document_text, metadata, cosine_distance, chunk_id in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            results["ids"][0],
        ):
            hits.append({
                "chunk_id": chunk_id,
                "text": document_text,
                "score": 1 - cosine_distance,   # cosine distance -> similarity
                **metadata,
            })
        return hits