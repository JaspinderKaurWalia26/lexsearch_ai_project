import re

from groq import Groq

from app.logger import setup_logger

logger = setup_logger(__name__)

# Basic safety patterns to prevent injection & malicious inputs
REJECT_PATTERNS = re.compile(
    r'<[^>]+'
    r'|javascript\s*:'
    r'|on\w+\s*='
    r'|ignore\s+(previous|all|above)\s+instructions'
    r'|forget\s+(previous|all|above)\s+instructions'
    r'|system\s*prompt'
    r'|union\s+select|drop\s+table'
    r'|;\s*(drop|delete|update|insert)',
    re.IGNORECASE
)

UNSAFE_KEYWORDS = re.compile(
    r'\b(password|credit.?card|ssn|social.?security\s*(?:no\.?|num(?:ber)?))\b',
    re.IGNORECASE
)

_CLEAN_QUERY_PATTERN = re.compile(r"^[a-zA-Z0-9\s\?\.\,\'\"!\-§]+$")

# Common words in US Legal/Tax queries to bypass LLM correction (saves latency)
_COMMON_LEGAL_WORDS = {
    "what", "where", "when", "who", "why", "how", "define", "definition",
    "is", "are", "was", "were", "does", "do", "under", "act", "section", "sec",
    "law", "court", "judgment", "ruling", "tax", "irs", "publication", "pub",
    "investment", "adviser", "company", "securities", "exchange", "sarbanes", 
    "oxley", "title", "regulation", "rule", "penalty", "civil", "violating"
}


def validate_input(text: str) -> str:
    """
    Input Validation Guardrail:
    Checks length and filters common injection attempts.
    """
    cleaned = text.strip()
    if not cleaned:
        logger.warning("Empty input provided")
        raise ValueError("Please enter a valid question.")

    if len(cleaned) > 500:
        logger.warning(f"Input too long: {len(cleaned)} chars")
        raise ValueError("Your question is too long. Please keep it under 500 characters.")

    if REJECT_PATTERNS.search(cleaned):
        logger.warning(f"Dangerous pattern detected in input: '{cleaned[:50]}'")
        raise ValueError("Invalid query. Code symbols or instruction overrides are not allowed.")

    return cleaned


def rewrite_query(text: str, groq_client: Groq) -> tuple[str, bool]:
    """
    Query Spelling Corrector Guardrail:
    Corrects legal spelling errors (e.g. 'sarbans oxly' -> 'Sarbanes-Oxley')
    using Groq API. Clean queries are bypassed to save API latency.
    """
    words = text.strip().split()
    clean_words = [word.strip("?.,!\"'").lower() for word in words]

    # Quick bypass check
    is_clean = bool(_CLEAN_QUERY_PATTERN.match(text))
    known_word_count = sum(1 for word in clean_words if word in _COMMON_LEGAL_WORDS)
    known_ratio = known_word_count / len(clean_words) if clean_words else 0.0

    if is_clean and known_ratio >= 0.7:
        logger.info(f"Clean query — LLM correction bypassed (known_ratio={known_ratio:.2f})")
        return text, False

    logger.info(f"Rewriting query to fix typos (known_ratio={known_ratio:.2f})...")

    prompt = f"""You are a spelling corrector for a US Tax and Federal Law research assistant.
The user is asking legal queries about US Acts, IRS Publications, Tax codes, and Court Judgments.

RULES:
1. ONLY fix spelling and clear typos. Do NOT rephrase or rewrite.
2. If the query is already correct, return it EXACTLY as is.
3. Output ONLY the corrected text. No explanations or extra words.

Examples:
- "wht is sarbans oxly" -> "what is sarbanes-oxley"
- "invesment advisr act" -> "investment advisers act"
- "sec 202 under invesment company act" -> "sec 202 under investment company act"
- "what is irs pub 17" -> "what is irs pub 17"

Query: {text}
Corrected:"""

    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=100,
        )
        corrected_text = completion.choices[0].message.content.strip()
        
        if not corrected_text or len(corrected_text) > len(text) * 2:
            return text, False

        was_corrected = corrected_text.lower() != text.lower()
        if was_corrected:
            logger.info(f"Corrected query from '{text}' -> '{corrected_text}'")
        return corrected_text, was_corrected

    except Exception as e:
        logger.warning(f"Query rewrite failed, using original query: {e}")
        return text, False


def check_output_safety(answer: str, groq_client: Groq) -> str:
    """
    Output Safety Guardrail:
    Blocks responses if they leak PII (passwords, credit card numbers, SSNs)
    or contain other unsafe/harmful content.
    """
    if UNSAFE_KEYWORDS.search(answer):
        logger.warning("Unsafe keyword found in answer — blocked.")
        return "I cannot share this information as it may violate privacy rules."

    prompt = """Analyze the following text. Reply with 'SAFE' if it contains general business or legal information.
Reply with 'UNSAFE' only if it contains passwords, credentials, social security numbers, or harmful content.

Text: {text}

Result (SAFE or UNSAFE):"""

    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt.format(text=answer[:300])}],
            temperature=0.0,
            max_tokens=10,
        )
        safety_verdict = completion.choices[0].message.content.strip().upper()
        if "UNSAFE" in safety_verdict:
            logger.warning("Guardrail caught unsafe answer.")
            return "I cannot share this information due to security policy."
        return answer
    except Exception as e:
        logger.error(f"Output guardrail failed: {e}")
        # Fail safe: output original answer if checker crashes
        return answer