"""
Milestone 1: Document parser
Extracts text page-by-page while preserving page index, which is
required later for exact legal citations.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # using the unambiguous package name to avoid the "fitz" PyPI naming clash

from app.logger import setup_logger

logger = setup_logger(__name__)


# Common govinfo.gov / COMPS PDF boilerplate that gets interleaved with real
# text during extraction (page footers, print job metadata, XML source tags,
# footnote amendment notes). This noise corrupts sentence flow mid-paragraph
# and weakens embeddings for otherwise-clean legal text.
BOILERPLATE_PATTERNS = [
    r"VerDate \w+ \d{1,2} \d{4} \d{2}:\d{2}:\d{2},? \w+ \d{1,2},? \d{4} Jkt \d+ PO \d+ Frm \d+ Fmt \d+ Sfmt \d+ G:\\COMP\\[\w\\.]+",
    r"G:\\COMP\\SEC\\[\w .]+\.XML",
    r"As Amended Through P\.L\. [\d–\-]+,? Enacted \w+ \d{1,2},? \d{4}",
    r"øReferences in brackets ø¿ are to title \d+, United States Code¿",
]


@dataclass
class PageContent:
    """One page of extracted text from a single source PDF, tagged with
    everything needed to build a citation back to that exact page."""
    page_no: int          # 1-indexed, matches what a human would cite
    text: str
    doc_name: str
    doc_type: str          # Act | Judgment | POV | Tax


@dataclass
class ParsedDocument:
    """A full parsed PDF: its pages plus metadata about the source document."""
    doc_name: str
    doc_type: str
    pages: list = field(default_factory=list)  # list[PageContent]

    @property
    def full_text(self) -> str:
        """Convenience accessor: all page texts joined back into one string."""
        return "\n".join(page.text for page in self.pages)


# Folder-name → doc_type mapping. Keep your raw PDFs organised like:
#   data/raw/acts/*.pdf
#   data/raw/judgments/*.pdf
#   data/raw/pov/*.pdf
#   data/raw/tax_docs/*.pdf
DOC_TYPE_MAP = {
    "acts": "Act",
    "judgements": "Judgment",
    "pov": "POV",
    "tax_docs": "Tax",
}


def clean_text(raw_text: str) -> str:
    """Strip known PDF boilerplate/footer noise, then collapse whitespace, preserving line breaks."""
    text = raw_text
    # Remove each known boilerplate pattern wherever it appears in the text
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Collapse repeated spaces/tabs on each line and drop now-empty lines
    # (e.g. lines left blank after boilerplate removal above)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
        if cleaned_line:
            cleaned_lines.append(cleaned_line)
    return "\n".join(cleaned_lines)


def parse_pdf(file_path: str, doc_type: str) -> ParsedDocument:
    """Parse a single PDF, keeping page numbers intact."""
    doc_name = Path(file_path).stem  # filename without extension, used as the document's display name
    pdf = fitz.open(file_path)

    pages = []
    for page_number, page in enumerate(pdf, start=1):  # start=1 so page numbers match human-readable citations
        raw_text = page.get_text("text")
        cleaned_text = clean_text(raw_text)
        if cleaned_text:  # skip blank pages
            pages.append(
                PageContent(
                    page_no=page_number,
                    text=cleaned_text,
                    doc_name=doc_name,
                    doc_type=doc_type,
                )
            )
    pdf.close()
    return ParsedDocument(doc_name=doc_name, doc_type=doc_type, pages=pages)


def parse_corpus(root_dir: str) -> list:
    """
    Walk data/raw/<category>/*.pdf and parse everything.
    Returns list[ParsedDocument].
    """
    root = Path(root_dir)
    documents = []

    # Iterate over each known category folder (acts, judgements, pov, tax_docs)
    # and tag every PDF inside it with the corresponding doc_type
    for folder, doc_type in DOC_TYPE_MAP.items():
        folder_path = root / folder
        if not folder_path.exists():
            continue
        for pdf_file in folder_path.glob("*.pdf"):
            logger.info(f"Parsing [{doc_type}] {pdf_file.name}...")
            documents.append(parse_pdf(str(pdf_file), doc_type))

    return documents


if __name__ == "__main__":
    # Quick manual test — run this file directly to sanity-check parsing
    # against your local data/raw folder
    docs = parse_corpus("../data/raw")
    logger.info(f"Parsed {len(docs)} documents")
    for document in docs[:2]:
        logger.info(f"{document.doc_name} {document.doc_type} {len(document.pages)} pages")