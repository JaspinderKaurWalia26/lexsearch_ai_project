import re
import uuid
from dataclasses import dataclass, asdict

from app.logger import setup_logger

logger = setup_logger(__name__)

# Split pattern: matches line breaks followed by a heading keyword
SPLIT_PATTERN = re.compile(
    r'\n\s*(?=Sec\.\s+\d+|SEC\.\s+\d+|Section\s+\d+|SECTION\s+\d+|§\s*\d+|Article\s+[IVXLC\d]+|ARTICLE\s+[IVXLC\d]+)'
)

# Matches a section heading at the start of a split segment — used to detect
# and update the current section reference in the hierarchy state.
HEADING_START_PATTERN = re.compile(
    r'^\s*(Sec\.\s+\d+[A-Za-z]?|SEC\.\s+\d+[A-Za-z]?|Section\s+\d+[A-Za-z]?|SECTION\s+\d+[A-Za-z]?|§\s*\d+[A-Za-z]?|Article\s+[IVXLC\d]+|ARTICLE\s+[IVXLC\d]+)\b'
)

# Matches one or more consecutive parenthesised markers at the start of a segment
# (e.g. "(a)", "(a)(11)", "(i)"). Note: \w+ matches any word characters inside the
# parens, so this also picks up roman numerals like "(i)"/"(ii)" and letters like "(B)",
# not just plain subsection/paragraph digits — used to update subsection/paragraph level.
PARENS_PATTERN = re.compile(r'^\s*(\(\w+\)(?:\s*\(\w+\))*)')

# Target chunk sizes for logical chunking
MAX_CHUNK_CHARS = 4000
CHUNK_TARGET_CHARS = 1200
CHUNK_OVERLAP_CHARS = 150

# Minimum character length below which a non-semantic segment is discarded
# (e.g. lone page numbers or stray punctuation).
MIN_SEGMENT_CHARS = 40

# Minimum character length for a sliding-window sub-chunk to be kept.
MIN_WINDOW_CHUNK_CHARS = 120


@dataclass
class OKFChunk:
    """Open Knowledge Format record — one retrievable unit."""
    chunk_id: str
    doc_name: str
    doc_type: str
    page_no: int
    section_ref: str        # e.g. "Sec. 202(a)(11)"
    text: str

    def to_dict(self):
        return asdict(self)


def sliding_window(text: str, size: int = CHUNK_TARGET_CHARS, overlap: int = CHUNK_OVERLAP_CHARS):
    """Fallback for logical pieces that are still too long (e.g. > 4000 characters)."""
    if len(text) <= size:
        yield text
        return
    start = 0
    while start < len(text):
        yield text[start:start + size]
        start += size - overlap


def chunk_page(page_text: str, doc_name: str, doc_type: str, page_no: int, hierarchy_state: dict) -> list:
    """Turn one page's text into OKFChunk records using logical splitting and hierarchy tracking."""
    chunks = []

    text_segments = SPLIT_PATTERN.split(page_text)

    for text_segment in text_segments:
        segment_text = text_segment.strip()
        if not segment_text:
            continue

        # Check if this segment opens a new section heading; if so, update current_section
        # to the new heading and clear the active_letter/active_number sub-levels, since a
        # new top-level section starts a fresh subsection/paragraph count.
        heading_match = HEADING_START_PATTERN.match(segment_text)
        if heading_match:
            heading = re.sub(r'\s+', ' ', heading_match.group(1)).strip()
            hierarchy_state["current_section"] = heading
            hierarchy_state["active_letter"] = ""
            hierarchy_state["active_number"] = ""

        # Check if this segment opens with parenthesised subsection markers (e.g. (a) or (11)).
        parens_match = PARENS_PATTERN.match(segment_text)
        if parens_match:
            markers = re.findall(r'\(\w+\)', parens_match.group(1))
            for marker in markers:
                # Single alphabetic character markers, e.g. "(a)" or "(i)"/"(v)" (roman
                # numerals are also single letters and will match here too) are treated
                # as the "letter" level, and reset active_number since it belongs to
                # the previous letter level.
                if re.match(r'^\([a-zA-Z]\)$', marker):
                    hierarchy_state["active_letter"] = marker
                    hierarchy_state["active_number"] = ""
                # Any marker containing a digit, e.g. "(11)", is treated as the
                # "number" level. Markers that are neither a single letter nor
                # contain a digit (e.g. multi-letter roman numerals like "(ii)")
                # fall through and do not update the hierarchy state.
                elif re.search(r'\d+', marker):
                    hierarchy_state["active_number"] = marker

        # Build the full citation reference from the current hierarchy state.
        section_parts = []
        if hierarchy_state.get("current_section"):
            section_parts.append(hierarchy_state["current_section"])
        if hierarchy_state.get("active_letter"):
            section_parts.append(hierarchy_state["active_letter"])
        if hierarchy_state.get("active_number"):
            section_parts.append(hierarchy_state["active_number"])

        section_ref = "".join(section_parts)

        # Always keep segments that start a heading or subsection marker, even if
        # they are short. Discard other very short scraps (e.g. lone page numbers).
        is_structural = heading_match or parens_match
        if len(segment_text) < MIN_SEGMENT_CHARS and not is_structural:
            continue

        # For very long segments, break them into overlapping windows to stay
        # within the embedding model's token budget.
        if len(segment_text) > MAX_CHUNK_CHARS:
            for window_chunk in sliding_window(segment_text):
                if len(window_chunk.strip()) < MIN_WINDOW_CHUNK_CHARS:
                    continue
                chunks.append(
                    OKFChunk(
                        chunk_id=str(uuid.uuid4()),
                        doc_name=doc_name,
                        doc_type=doc_type,
                        page_no=page_no,
                        section_ref=section_ref,
                        text=window_chunk.strip(),
                    )
                )
        else:
            chunks.append(
                OKFChunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_name=doc_name,
                    doc_type=doc_type,
                    page_no=page_no,
                    section_ref=section_ref,
                    text=segment_text,
                )
            )

    return chunks


def chunk_document(parsed_doc) -> list:
    """Chunk every page of a ParsedDocument. Returns list[OKFChunk]."""
    all_chunks = []

    # Hierarchy state is carried across page boundaries so that sections that
    # span multiple pages are cited correctly.
    hierarchy_state = {
        "current_section": "",
        "active_letter": "",
        "active_number": "",
    }

    for page in parsed_doc.pages:
        all_chunks.extend(
            chunk_page(page.text, parsed_doc.doc_name, parsed_doc.doc_type, page.page_no, hierarchy_state)
        )
    return all_chunks


if __name__ == "__main__":
    from app.parser import parse_corpus

    docs = parse_corpus("data/raw")
    total_chunks = 0
    for document in docs:
        chunks = chunk_document(document)
        total_chunks += len(chunks)
        logger.info(f"{document.doc_name}: {len(chunks)} chunks")
    logger.info(f"Total OKF chunks: {total_chunks}")