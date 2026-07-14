import re

from app.vector_store import VectorStore
from app.keyword_store import KeywordStore

VEC_ALPHA = 0.70   # vector contributes 70% of the final score
KW_ALPHA  = 0.30   # keyword contributes 30% (boosted for better factual recall)

# --- query rewriting helpers -------------------------------------------------

# Regex for definitional questions: "what is X", "define X", "definition of X",
# "what does X mean", "how is X defined" etc.
_DEFN_QUESTION = re.compile(
    r'^(?:what\s+is\s+(?:the\s+)?(?:definition\s+of\s+)?|'
    r'what\s+are\s+(?:the\s+)?|'
    r'define\s+|'
    r'definition\s+of\s+|'
    r'what\s+does\s+.+?\s+mean\??$|'
    r'how\s+is\s+.+?\s+defined)',
    re.IGNORECASE,
)

# Regex for factual lookup questions: "what is the short title of X",
# "when was X enacted", "who may", etc.  For these we preserve the core phrase
# (e.g. "short title") so BM25 targets the actual statutory heading.
_FACTUAL_QUESTION = re.compile(
    r'^(?:what\s+is\s+the\s+|what\s+are\s+the\s+|'
    r'when\s+(?:is|was|were)\s+(?:the\s+)?|'
    r'who\s+(?:is|are|may|can|shall)\s+(?:the\s+)?|'
    r'how\s+(?:many|much|long|often)\s+)',
    re.IGNORECASE,
)

# Strip leading question framing to extract the core entity
_STRIP_PREFIX = re.compile(
    r'^(?:what\s+is\s+(?:the\s+)?(?:definition\s+of\s+)?|'
    r'what\s+are\s+(?:the\s+)?|'
    r'define\s+|'
    r'definition\s+of\s+|'
    r'how\s+(?:is|are)\s+|'
    r'tell\s+me\s+(?:about\s+)?(?:the\s+meaning\s+of\s+)?|'
    r'explain\s+(?:the\s+)?|'
    r'describe\s+(?:the\s+)?)',
    re.IGNORECASE,
)

# Strip trailing act/law-reference phrases (e.g. "under this act", "pursuant to
# this act", "as defined in this act", "of Public Law 112-106") along with any
# punctuation that immediately follows them. Note: this does NOT strip a bare
# trailing "?" or "." on its own — only when one of the phrases above precedes it.
_STRIP_SUFFIX = re.compile(
    r'\s*(?:under\s+this\s+act|under\s+the\s+act|in\s+this\s+act|'
    r'pursuant\s+to\s+this\s+act|as\s+defined\s+in\s+this\s+act|'
    r'of\s+(?:public\s+law|law|p\.?l\.?|act)\s+[\d\-]+)\s*\??\.?$',
    re.IGNORECASE,
)

_STOP_WORDS = re.compile(
    r'\b(a|an|the|this|that|these|those|of|in|under|to|for|'
    r'and|or|is|are|was|were|be|been|by|with|from|as|at|its|it|'
    r'on|about|which|pursuant|said|such)\b',
    re.IGNORECASE,
)


def _extract_entity(question: str) -> str:
    """Pull the core legal entity out of a natural-language question."""
    core_entity = _STRIP_PREFIX.sub('', question.strip())
    core_entity = _STRIP_SUFFIX.sub('', core_entity)
    core_entity = re.sub(r'\?$', '', core_entity).strip()
    # Remove leading articles
    core_entity = re.sub(r'^(?:a|an|the)\s+', '', core_entity, flags=re.IGNORECASE)
    return core_entity.strip()


def build_keyword_query(question: str) -> str:
    """
    Rewrite a natural-language question into an optimised BM25 query string.

    Strategy (ORDER MATTERS — more specific patterns checked first):
    1. Factual lookup ("what is the short title of X") -> preserve noun phrase so
       BM25 targets headings like "Short title"/"cited as" in the document.
    2. Definitional ("what is/define X") -> "<entity> means" for definition phrase-match.
    3. Fallback -> strip stopwords for BM25 entity matching.
    """
    normalized_query = question.strip()

    # --- 1. Factual lookup: checked FIRST because it is more specific ---
    # e.g. "What is the short title of Public Law 112-106?"
    #   -> "short title of Public Law 112-106"   (keeps doc identifier for BM25!)
    # Do NOT apply _STRIP_SUFFIX here — "of Public Law 112-106" is essential
    # disambiguation when many PDFs have "short title" sections.
    if _FACTUAL_QUESTION.match(normalized_query):
        core = re.sub(
            r'^(?:what\s+is\s+the\s+|what\s+are\s+the\s+|'
            r'when\s+(?:is|was|were)\s+(?:the\s+)?|'
            r'who\s+(?:is|are|may|can|shall)\s+(?:the\s+)?|'
            r'how\s+(?:many|much|long|often)\s+)',
            '', normalized_query, flags=re.IGNORECASE
        )
        core = re.sub(r'\?$', '', core).strip()  # only strip trailing '?'
        if core:
            return core

    # --- 2. Definitional question ---
    is_definition_question = bool(_DEFN_QUESTION.match(normalized_query))
    entity = _extract_entity(question)
    if is_definition_question and entity:
        # e.g. "investment adviser means" – will phrase-match the definition
        return f"{entity} means"

    # --- 3. Fallback: strip stopwords for BM25 entity matching ---
    filtered_query = _STOP_WORDS.sub(' ', question)
    filtered_query = re.sub(r'[^a-zA-Z0-9§.\-\' ]+', ' ', filtered_query)
    return re.sub(r'\s+', ' ', filtered_query).strip() or question


# --- hybrid search -----------------------------------------------------------

class HybridSearch:
    def __init__(self):
        self.vector_store = VectorStore()
        self.keyword_store = KeywordStore()

    def search(self, query: str, top_k: int = 5, fetch_k: int = 50) -> list:
        keyword_query = build_keyword_query(query)

        vector_hits  = self.vector_store.search(query, top_k=fetch_k)
        keyword_hits = self.keyword_store.search(keyword_query, top_k=fetch_k)

        # ---- normalise scores to [0, 1] within each result list -------------
        max_vector_score = max((vector_hit["score"] for vector_hit in vector_hits),  default=1.0) or 1.0
        max_keyword_score  = max((keyword_hit["score"] for keyword_hit in keyword_hits), default=1.0) or 1.0

        fused_scores: dict = {}   # chunk_id -> combined score
        chunk_metadata: dict    = {}   # chunk_id -> hit record

        for vector_hit in vector_hits:
            chunk_id = vector_hit["chunk_id"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + VEC_ALPHA * (vector_hit["score"] / max_vector_score)
            chunk_metadata[chunk_id] = vector_hit

        for keyword_hit in keyword_hits:
            chunk_id = keyword_hit["chunk_id"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + KW_ALPHA * (keyword_hit["score"] / max_keyword_score)
            chunk_metadata.setdefault(chunk_id, keyword_hit)

        ranked_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [{"fused_score": fused_score, **chunk_metadata[chunk_id]} for chunk_id, fused_score in ranked_results]