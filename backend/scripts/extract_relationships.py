import sys
import os
import re
import json
from pathlib import Path

# Add project root to sys.path so app package can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.keyword_store import KeywordStore
from app.logger import setup_logger

logger = setup_logger(__name__)


def clean_doc_name(name: str) -> str:
    """Format standard document identifiers to human-readable names."""
    # Convert service-ll-usrep-usrep304-usrep304064-usrep304064 to 304 U.S. 64
    match = re.search(r'usrep(\d+)-usrep\d*(\d+)', name)
    if match:
        vol = int(match.group(1))
        page = int(match.group(2))
        return f"{vol} U.S. {page}"
    
    # Clean up standard comps names
    if name.startswith("COMPS-"):
        return name
    if name.startswith("PLAW-"):
        return name
    if name.startswith("p") and name[1:].isdigit():
        return f"IRS Pub. {name[1:]}"
    return name


def main() -> None:
    logger.info("Loading keyword store...")
    keyword_store = KeywordStore()
    
    # Step 1: Group chunks by document name
    doc_chunks = {}
    doc_types = {}
    for chunk_text, chunk_metadata in zip(keyword_store.documents, keyword_store.metadatas):
        doc_name = chunk_metadata.get("doc_name")
        doc_type = chunk_metadata.get("doc_type")
        doc_types[doc_name] = doc_type
        if doc_name not in doc_chunks:
            doc_chunks[doc_name] = []
        doc_chunks[doc_name].append(chunk_text)
        
    logger.info(f"Loaded {len(doc_chunks)} documents.")
    
    # Step 2: Define patterns for target documents
    doc_patterns = {}
    for doc_name, doc_type in doc_types.items():
        patterns = []
        
        # Standard usrep citations: e.g. "304 U.S. 64"
        match = re.search(r'usrep(\d+)-usrep\d*(\d+)', doc_name)
        if match:
            vol = int(match.group(1))
            page = int(match.group(2))
            patterns.append(re.compile(rf'{vol}\s*U\.?\s*S\.?\s*{page}', re.IGNORECASE))
            
        # Comps identifiers: e.g. "COMPS-1878"
        if doc_name.startswith("COMPS-"):
            num = doc_name.split("-")[1]
            patterns.append(re.compile(rf'COMPS\s*-\s*{num}', re.IGNORECASE))
            patterns.append(re.compile(rf'COMPS\s*{num}', re.IGNORECASE))
            
        # Public laws: e.g. "PLAW-112publ106" -> "Public Law 112-106"
        if doc_name.startswith("PLAW-"):
            match_pl = re.search(r'PLAW-(\d+)publ(\d+)', doc_name)
            if match_pl:
                pl_vol = match_pl.group(1)
                pl_num = match_pl.group(2)
                patterns.append(re.compile(rf'Public\s+Law\s+{pl_vol}\s*-\s*{pl_num}', re.IGNORECASE))
                patterns.append(re.compile(rf'P\.?\s*L\.?\s+{pl_vol}\s*-\s*{pl_num}', re.IGNORECASE))
                
        # IRS Publications: e.g. "p17" -> "Publication 17" or "Pub 17"
        if doc_name.startswith("p") and doc_name[1:].isdigit():
            pub_num = doc_name[1:]
            patterns.append(re.compile(rf'Publication\s+{pub_num}\b', re.IGNORECASE))
            patterns.append(re.compile(rf'Pub\.\s+{pub_num}\b', re.IGNORECASE))
            patterns.append(re.compile(rf'Pub\s+{pub_num}\b', re.IGNORECASE))
            
        # Specific well-known names
        if doc_name == "COMPS-1878":  # Investment Advisers Act of 1940
            patterns.append(re.compile(r'Investment\s+Advisers\s+Act', re.IGNORECASE))
        elif doc_name == "COMPS-1879" or doc_name == "COMPS-252":  # Investment Company Act of 1940
            patterns.append(re.compile(r'Investment\s+Company\s+Act', re.IGNORECASE))
        elif doc_name == "COMPS-1884":  # Securities Exchange Act of 1934
            patterns.append(re.compile(r'Securities\s+Exchange\s+Act', re.IGNORECASE))
            patterns.append(re.compile(r'Exchange\s+Act\s+of\s+1934', re.IGNORECASE))
        elif doc_name == "COMPS-1883":  # Securities Act of 1933
            patterns.append(re.compile(r'Securities\s+Act\s+of\s+1933', re.IGNORECASE))
        elif doc_name == "title17":
            patterns.append(re.compile(r'Title\s+17\b', re.IGNORECASE))
            patterns.append(re.compile(r'Copyright\s+Act', re.IGNORECASE))
            
        if patterns:
            doc_patterns[doc_name] = patterns
            
    # Step 3: Scan documents for citations
    relationships = []
    
    for source_doc_name, chunks in doc_chunks.items():
        source_doc_type = doc_types[source_doc_name]
        source_label = clean_doc_name(source_doc_name)
        
        # Combine text for matching
        full_doc_text = " ".join(chunks)
        
        for target_doc_name, patterns in doc_patterns.items():
            if source_doc_name == target_doc_name:
                continue
                
            for pattern in patterns:
                match = pattern.search(full_doc_text)
                if match:
                    # Find a matching paragraph/context block around the citation
                    start = max(0, match.start() - 150)
                    end = min(len(full_doc_text), match.end() + 150)
                    context = full_doc_text[start:end].strip()
                    if start > 0:
                        context = "..." + context
                    if end < len(full_doc_text):
                        context = context + "..."
                        
                    relationships.append({
                        "source": source_doc_name,
                        "source_type": source_doc_type,
                        "source_label": source_label,
                        "target": target_doc_name,
                        "target_type": doc_types[target_doc_name],
                        "target_label": clean_doc_name(target_doc_name),
                        "context": context
                    })
                    break  # Stop checking patterns for this target once matched
                    
    logger.info(f"Extracted {len(relationships)} relationships.")
    
    # Save output
    output_path = "data/processed/document_relationships.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(relationships, f, indent=2)
        
    logger.info(f"Saved citation graph to {output_path}")


if __name__ == "__main__":
    main()
