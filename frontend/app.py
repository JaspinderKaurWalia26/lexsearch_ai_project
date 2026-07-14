import html
import json
import os
import re
import time
from datetime import datetime

import requests
import streamlit as st

# ─────────────────────────── Page Config ────────────────────────────
st.set_page_config(
    page_title="LexSearch AI — Legal Research Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── Custom CSS ─────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

/* Base theme override */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #0f172a !important;
}

/* Softer silver-gray background to significantly reduce screen glare */
.stApp {
    background: linear-gradient(135deg, #e2e8f0 0%, #cbd5e1 50%, #94a3b8 100%);
    min-height: 100vh;
}

/* Hide default Streamlit header */
#MainMenu, footer, header { visibility: hidden; }

/* Custom header with a more defined border */
.lex-header {
    background: rgba(255, 255, 255, 0.4);
    border: 1px solid rgba(79,70,229,0.22);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 28px;
    backdrop-filter: blur(10px);
}
.lex-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #3730a3, #5b21b6, #6b21a8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.2;
}
.lex-subtitle {
    color: #334155;
    font-size: 0.95rem;
    margin-top: 6px;
    font-weight: 400;
}

/* Search input box - slightly darker background for better contrast */
.stTextInput > div > div > input {
    background: #f8fafc !important;
    border: 1.5px solid rgba(79,70,229,0.3) !important;
    border-radius: 12px !important;
    color: #0f172a !important;
    font-size: 1.05rem !important;
    padding: 14px 18px !important;
    box-shadow: inset 0 1px 2px rgba(0,0,0,0.05) !important;
    transition: border-color 0.2s;
}
.stTextInput > div > div > input:focus {
    border-color: #4338ca !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.15) !important;
}

/* Search button */
.stButton > button {
    background: linear-gradient(135deg, #3730a3, #5b21b6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 32px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.3px !important;
    box-shadow: 0 4px 12px rgba(55, 48, 163, 0.2) !important;
    transition: all 0.2s !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #312e81, #4c1d95) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(55, 48, 163, 0.3) !important;
}

/* Answer card - distinct white container with defined border */
.answer-card {
    background: #ffffff;
    border: 1.5px solid rgba(79,70,229,0.22);
    border-radius: 16px;
    padding: 28px 32px;
    margin: 20px 0;
    box-shadow: 0 6px 24px rgba(0,0,0,0.06);
    backdrop-filter: blur(8px);
    animation: fadeIn 0.4s ease;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
.answer-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #3730a3;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 12px;
}
.answer-text {
    color: #0f172a;
    font-size: 1.05rem;
    line-height: 1.75;
    font-weight: 400;
}
.answer-text p {
    margin-bottom: 12px;
}
.answer-text strong {
    color: #5b21b6;
}
.answer-text blockquote {
    border-left: 4px solid #3730a3;
    background: rgba(79,70,229,0.05);
    padding: 12px 18px;
    margin: 16px 0;
    color: #1e293b;
    font-style: normal;
    border-radius: 6px;
}
.answer-text ul, .answer-text ol {
    margin-left: 24px;
    margin-bottom: 14px;
}
.answer-text li {
    margin-bottom: 6px;
}
.answer-text h3 {
    color: #3730a3;
    font-size: 1.2rem;
    margin-top: 20px;
    margin-bottom: 10px;
    font-weight: 600;
}
.answer-text h4 {
    color: #5b21b6;
    font-size: 1.05rem;
    margin-top: 16px;
    margin-bottom: 6px;
    font-weight: 600;
}
.answer-text code {
    background: rgba(79,70,229,0.1);
    color: #b45309;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: monospace;
    font-size: 0.9rem;
}

/* Confidence badges with stronger outlines */
.badge-high   { background: rgba(34,197,94,0.12); color: #14532d; border: 1.5px solid rgba(34,197,94,0.3); }
.badge-medium { background: rgba(251,191,36,0.12); color: #713f12; border: 1.5px solid rgba(251,191,36,0.3); }
.badge-low    { background: rgba(239,68,68,0.12);  color: #7f1d1d; border: 1.5px solid rgba(239,68,68,0.3); }
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* Citation card */
.citation-card {
    background: rgba(255,255,255,0.7);
    border: 1.5px solid rgba(79,70,229,0.15);
    border-radius: 10px;
    padding: 14px 18px;
    margin: 8px 0;
    transition: all 0.2s;
}
.citation-card:hover {
    border-color: rgba(79,70,229,0.4);
    background: #ffffff;
    box-shadow: 0 4px 12px rgba(0,0,0,0.03);
}
.citation-docname {
    color: #5b21b6;
    font-weight: 600;
    font-size: 0.9rem;
}
.citation-meta {
    color: #334155;
    font-size: 0.78rem;
    margin-top: 3px;
}
.citation-type {
    display: inline-block;
    background: rgba(79,70,229,0.08);
    color: #3730a3;
    border-radius: 4px;
    padding: 1px 7px;
    font-size: 0.7rem;
    font-weight: 600;
    margin-right: 6px;
}

/* Sidebar in Light Mode */
[data-testid="stSidebar"] {
    background: #e2e8f0 !important;
    border-right: 1px solid rgba(79,70,229,0.15) !important;
}

/* History item */
.history-item {
    background: rgba(255, 255, 255, 0.5);
    border: 1px solid rgba(79,70,229,0.15);
    border-radius: 8px;
    padding: 10px 14px;
    margin: 6px 0;
    cursor: pointer;
    color: #334155;
    font-size: 0.82rem;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Stats chips */
.stat-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255,255,255,0.6);
    border: 1px solid rgba(79,70,229,0.15);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.8rem;
    color: #334155;
    margin-right: 8px;
}

/* Divider */
.lex-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(79,70,229,0.22), transparent);
    margin: 20px 0;
}

/* Spinner overlay */
.searching-text {
    color: #3730a3;
    font-size: 0.9rem;
    text-align: center;
    padding: 12px 0;
    animation: pulse 1.5s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

/* Example questions */
.example-btn {
    background: rgba(255, 255, 255, 0.5) !important;
    border: 1px solid rgba(79,70,229,0.15) !important;
    color: #334155 !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    padding: 6px 10px !important;
    width: 100% !important;
    text-align: left !important;
}

/* Metric block */
.metric-block {
    background: rgba(255, 255, 255, 0.5);
    border: 1px solid rgba(79,70,229,0.15);
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
}
.metric-value { font-size: 1.8rem; font-weight: 700; color: #3730a3; }
.metric-label { font-size: 0.75rem; color: #475569; margin-top: 2px; text-transform: uppercase; letter-spacing: 1px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────── Constants ──────────────────────────────
def _get_backend_base_url() -> str:
    """
    Resolve the FastAPI backend URL. Priority:
      1. BACKEND_API_URL environment variable (works for HF Spaces, Docker, etc.)
      2. st.secrets["BACKEND_API_URL"] (Streamlit Community Cloud secrets.toml)
      3. localhost fallback (local development, both servers on one machine)
    """
    env_url = os.environ.get("BACKEND_API_URL")
    if env_url:
        return env_url.rstrip("/")
    try:
        return st.secrets["BACKEND_API_URL"].rstrip("/")
    except Exception:
        return "http://localhost:8000"


BACKEND_BASE_URL = _get_backend_base_url()
API_URL = f"{BACKEND_BASE_URL}/query"
HEALTH_URL = f"{BACKEND_BASE_URL}/health"

EXAMPLE_QUESTIONS = [
    "What is the short title of the Sarbanes-Oxley Act?",
    "What does the Securities Exchange Act of 1934 regulate?",
    "What is the definition of an investment adviser?",
    "What are the findings about investment companies under the Investment Company Act?",
    "What does Title II of the Civil Rights Act of 1964 prohibit?",
    "What is the definition of a record under the Privacy Act?",
    "What are the main provisions of the Dodd-Frank Act?",
    "What is IRS Publication 17 about?",
]

DOC_TYPE_COLORS = {
    "Act": "#4f46e5",
    "Judgment": "#16a34a",
    "POV": "#ea580c",
    "Tax": "#d97706",
}

# ─────────────────────────── Session State ──────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "current_q" not in st.session_state:
    st.session_state.current_q = ""
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0

# ─────────────────────────── Helper Fns ─────────────────────────────
@st.cache_data
def load_relationships():
    """
    Fetch the citation graph from the backend API instead of reading a local
    file — the frontend is deployed separately (Streamlit Community Cloud)
    from the backend (Hugging Face Spaces), so no local data/ folder exists
    here at runtime.
    """
    try:
        resp = requests.get(f"{BACKEND_BASE_URL}/relationships", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return []


def check_api_health():
    try:
        resp = requests.get(HEALTH_URL, timeout=3)
        return resp.status_code == 200
    except:
        return False


def query_api(question: str, top_k: int = 10):
    try:
        resp = requests.post(API_URL, json={"question": question, "top_k": top_k}, timeout=45)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"API Error {resp.status_code}"
    except requests.ConnectionError:
        return None, "Cannot connect to server. Is the FastAPI server running on port 8000?"
    except Exception as e:
        return None, str(e)


def confidence_badge(level: str) -> str:
    label = {"high": "● High", "medium": "◉ Medium", "low": "○ Low"}.get(level, level)
    cls = f"badge-{level}"
    return f'<span class="badge {cls}">{label} Confidence</span>'


def parse_markdown(text: str) -> str:
    # First, escape HTML characters for security
    escaped = html.escape(text)
    
    # Split by newlines
    lines = escaped.split('\n')
    in_quote = False
    in_list = False
    list_type = None  # 'ul' or 'ol'
    parsed_lines = []
    
    for line in lines:
        stripped = line.strip()
        
        # Check list items
        # Note: HTML escape keeps '-' and '*' and digits as is
        is_bullet = stripped.startswith('- ') or stripped.startswith('* ')
        is_num = bool(re.match(r'^\d+\.\s+', stripped))
        is_quote = stripped.startswith('&gt;')  # > is escaped to &gt;
        is_h3 = stripped.startswith('### ')
        is_h4 = stripped.startswith('#### ')
        
        # Close list if no longer in list
        if in_list and not (is_bullet or is_num) and stripped:
            parsed_lines.append(f'</{list_type}>')
            in_list = False
            list_type = None
            
        # Close blockquote if no longer in blockquote
        if in_quote and not is_quote and stripped:
            parsed_lines.append('</blockquote>')
            in_quote = False
            
        if is_quote:
            if not in_quote:
                parsed_lines.append('<blockquote>')
                in_quote = True
            quote_content = stripped[4:].strip()
            # Unescape quotes inside the blockquote for better display
            quote_content = quote_content.replace('&#x27;', "'").replace('&quot;', '"').replace('&amp;', '&')
            parsed_lines.append(quote_content)
        elif is_bullet:
            if not in_list or list_type != 'ul':
                if in_list:
                    parsed_lines.append(f'</{list_type}>')
                parsed_lines.append('<ul>')
                in_list = True
                list_type = 'ul'
            item_text = stripped[2:].strip()
            parsed_lines.append(f'<li>{item_text}</li>')
        elif is_num:
            if not in_list or list_type != 'ol':
                if in_list:
                    parsed_lines.append(f'</{list_type}>')
                parsed_lines.append('<ol>')
                in_list = True
                list_type = 'ol'
            item_text = re.sub(r'^\d+\.\s+', '', stripped).strip()
            parsed_lines.append(f'<li>{item_text}</li>')
        elif is_h3:
            parsed_lines.append(f'<h3>{stripped[4:].strip()}</h3>')
        elif is_h4:
            parsed_lines.append(f'<h4>{stripped[5:].strip()}</h4>')
        else:
            if stripped == "":
                parsed_lines.append('<br>')
            else:
                parsed_lines.append(f'<p>{stripped}</p>')
                
    if in_list:
        parsed_lines.append(f'</{list_type}>')
    if in_quote:
        parsed_lines.append('</blockquote>')
        
    result = '\n'.join(parsed_lines)
    
    # Parse inline formatting
    # **bold** -> <strong>bold</strong>
    result = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', result)
    # *italic* -> <em>italic</em>
    result = re.sub(r'\*(.*?)\*', r'<em>\1</em>', result)
    # `code` -> <code>code</code>
    result = re.sub(r'`(.*?)`', r'<code>\1</code>', result)
    
    # Clean up empty block elements and extra spaces
    result = result.replace('<p><br></p>', '<br>')
    result = result.replace('<br>\n<br>', '<br>')
    result = result.replace('<p></p>', '')
    return result

# ─────────────────────────── Sidebar ────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 10px 0 20px'>
        <div style='font-size:1.3rem; font-weight:700; color:#a78bfa;'>⚖️ LexSearch AI</div>
        <div style='font-size:0.75rem; color:#475569; margin-top:4px;'>US Legal & Tax Research</div>
    </div>
    """, unsafe_allow_html=True)

    # API Status
    is_api_healthy = check_api_health()
    status_color = "#4ade80" if is_api_healthy else "#f87171"
    status_text = "API Online" if is_api_healthy else "API Offline"
    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:8px;
         background:rgba(15,23,42,0.7);border:1px solid rgba(99,102,241,0.2);
         border-radius:8px;padding:10px 14px;margin-bottom:20px;'>
        <div style='width:8px;height:8px;border-radius:50%;background:{status_color};
             box-shadow:0 0 6px {status_color};'></div>
        <span style='color:#94a3b8;font-size:0.82rem;'>{status_text}</span>
    </div>
    """, unsafe_allow_html=True)

    # Search settings
    st.markdown('<div style="color:#64748b;font-size:0.75rem;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">Search Settings</div>', unsafe_allow_html=True)
    top_k = st.slider("Retrieved Chunks", min_value=3, max_value=15, value=10, step=1,
                      help="More chunks = more context but slower response")

    st.markdown('<div class="lex-divider"></div>', unsafe_allow_html=True)

    # Example questions
    st.markdown('<div style="color:#64748b;font-size:0.75rem;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px;">Try These Questions</div>', unsafe_allow_html=True)
    for example_index, example_question in enumerate(EXAMPLE_QUESTIONS):
        if st.button(f"↗ {example_question[:55]}{'...' if len(example_question)>55 else ''}", key=f"eq_{example_index}",
                     help=example_question, use_container_width=True):
            st.session_state.current_q = example_question

    st.markdown('<div class="lex-divider"></div>', unsafe_allow_html=True)

    # Query history
    if st.session_state.history:
        st.markdown('<div style="color:#64748b;font-size:0.75rem;letter-spacing:1px;text-transform:uppercase;margin-bottom:10px;">Recent Queries</div>', unsafe_allow_html=True)
        for history_entry in reversed(st.session_state.history[-5:]):
            st.markdown(f'<div class="history-item">🔍 {history_entry["question"][:48]}{"..." if len(history_entry["question"])>48 else ""}</div>', unsafe_allow_html=True)

    # Stats
    if st.session_state.total_queries > 0:
        st.markdown('<div class="lex-divider"></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-block">
            <div class="metric-value">{st.session_state.total_queries}</div>
            <div class="metric-label">Queries This Session</div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────── Main Content ───────────────────────────
# Header
st.markdown("""
<div class="lex-header">
    <div class="lex-title">⚖️ LexSearch AI</div>
    <div class="lex-subtitle">
        Hybrid Semantic + Keyword Search across US Acts, Court Judgments, Legal POV Reports &amp; Tax Documents
    </div>
</div>
""", unsafe_allow_html=True)

# Search area
col_input, col_btn = st.columns([5, 1])
with col_input:
    question = st.text_input(
        label="question",
        label_visibility="collapsed",
        placeholder="Ask any legal question... e.g. 'What is the definition of a record under the Privacy Act?'",
        value=st.session_state.current_q,
        key="main_question_input"
    )
with col_btn:
    search_clicked = st.button("Search ⚡", type="primary", use_container_width=True)

# Trigger search
if (search_clicked or (question and question != st.session_state.get("last_query", ""))) and question.strip():
    st.session_state.last_query = question

    with st.spinner(""):
        st.markdown('<div class="searching-text">⚡ Searching through legal documents...</div>', unsafe_allow_html=True)
        result, error = query_api(question.strip(), top_k=top_k)

    if error:
        st.error(f"❌ {error}")
    elif result:
        st.session_state.total_queries += 1
        st.session_state.history.append({"question": question, "result": result, "timestamp": datetime.now()})

        answer = result.get("answer", "")
        citations = result.get("citations", [])
        confidence = result.get("confidence", "medium")
        chunks_used = result.get("retrieved_chunks", 0)

        # Answer card
        badge_html = confidence_badge(confidence)
        formatted_answer = parse_markdown(answer)
        st.markdown(f"""
        <div class="answer-card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
                <div class="answer-label">⚖ Legal Answer</div>
                {badge_html}
            </div>
            <div class="answer-text">{formatted_answer}</div>
        </div>
        """, unsafe_allow_html=True)

        # Stats row
        st.markdown(f"""
        <div style="margin:12px 0 20px;">
            <span class="stat-chip">📚 {chunks_used} chunks retrieved</span>
            <span class="stat-chip">📄 {len(citations)} source(s) cited</span>
        </div>
        """, unsafe_allow_html=True)

        # Citations
        if citations:
            st.markdown('<div class="lex-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div style="color:#64748b;font-size:0.75rem;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:12px;">📌 Legal Citations</div>', unsafe_allow_html=True)

            # Load document relationships for Citation Graph display
            relationships = load_relationships()

            for citation_index, citation in enumerate(citations, 1):
                doc_name = citation.get("doc_name", "—")
                dtype = citation.get("doc_type", "Document")
                dtype_color = DOC_TYPE_COLORS.get(dtype, "#818cf8")
                
                # Main citation card
                st.markdown(f"""<div class="citation-card" style="margin-bottom: 4px;">
<span class="citation-type" style="background:{dtype_color}22; color:{dtype_color};">{html.escape(str(dtype))}</span>
<span class="citation-docname">{html.escape(str(doc_name))}</span>
<div class="citation-meta">
📄 Page {html.escape(str(citation.get('page_no', '?')))}
{f'&nbsp;&nbsp;|&nbsp;&nbsp;🔖 {html.escape(str(citation.get("section_ref")))}' if citation.get('section_ref') else ''}
</div>
</div>""", unsafe_allow_html=True)
                
                # Check for document relationships (citation graph connections)
                related_in = [r for r in relationships if r["target"] == doc_name]
                related_out = [r for r in relationships if r["source"] == doc_name]
                
                if related_in or related_out:
                    with st.expander(f"🔗 View Citation Connections for {html.escape(str(doc_name))}"):
                        if related_in:
                            st.markdown("**Cited By (Incoming Connections):**")
                            for r in related_in[:5]:
                                st.markdown(f"- **{html.escape(r['source_label'])}** ({r['source_type']})  \n  *Context:* `{html.escape(r['context'][:180])}...`")
                        if related_out:
                            st.markdown("**Cites (Outgoing Connections):**")
                            for r in related_out[:5]:
                                st.markdown(f"- **{html.escape(r['target_label'])}** ({r['target_type']})  \n  *Context:* `{html.escape(r['context'][:180])}...`")
        else:
            st.markdown("""
            <div style='color:#475569;font-size:0.85rem;padding:12px;
                 background:rgba(15,23,42,0.5);border-radius:8px;margin-top:12px;'>
                ℹ️ No specific citations returned. The answer may be from general context.
            </div>
            """, unsafe_allow_html=True)

elif not question and not search_clicked:
    # Welcome state
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;'>
        <div style='font-size:3rem;margin-bottom:16px;'>⚖️</div>
        <div style='color:#475569;font-size:1rem;line-height:1.8;max-width:520px;margin:0 auto;'>
            Ask any question about US Acts, Court Judgments, CRS Legal Reports, 
            or IRS Tax Publications. The system will retrieve the most relevant 
            legal context and generate a grounded, cited answer.
        </div>
        <div style='margin-top:24px;display:flex;justify-content:center;gap:12px;flex-wrap:wrap;'>
            <span style='background:rgba(99,102,241,0.1);border:1px solid rgba(99,102,241,0.2);
                border-radius:999px;padding:4px 14px;color:#818cf8;font-size:0.78rem;'>📗 Acts</span>
            <span style='background:rgba(52,211,153,0.1);border:1px solid rgba(52,211,153,0.2);
                border-radius:999px;padding:4px 14px;color:#34d399;font-size:0.78rem;'>⚖️ Court Judgments</span>
            <span style='background:rgba(251,146,60,0.1);border:1px solid rgba(251,146,60,0.2);
                border-radius:999px;padding:4px 14px;color:#fb923c;font-size:0.78rem;'>📋 POV Reports</span>
            <span style='background:rgba(251,191,36,0.1);border:1px solid rgba(251,191,36,0.2);
                border-radius:999px;padding:4px 14px;color:#fbbf24;font-size:0.78rem;'>💰 Tax Documents</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Reset temp
if st.session_state.current_q:
    st.session_state.current_q = ""