"""
app.py — KYC Document Search Engine
====================================
Three-tab Streamlit interface:
  TAB 1: Upload & Process  — ingest PDFs, images, or ZIPs of either.
  TAB 2: Search by Owner   — strict metadata lookup on owner_name (no vectors).
  TAB 3: Search Metadata   — keyword search across every metadata field.

Accepted inputs (and only these):
    • PDF                                  (.pdf)
    • Images   — JPG, JPEG, PNG, WEBP, BMP, TIFF
    • ZIP archives — unpacked, then PDFs/images inside are processed.
      Anything else inside a ZIP is silently ignored.

Behaviours:
  - Session-isolated ChromaDB: the collection is wiped on every app start.
  - Duplicate guard: the same document won't be indexed twice in a session.
"""

import suppress_warnings  # noqa: F401  — must run first; silences chatty deps

import os
import streamlit as st
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title            = "KYC Search Engine",
    page_icon             = "🪪",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)

# ── Design system CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --navy:      #0a0f1e;
    --navy-card: #0f172a;
    --navy-edge: #1e293b;
    --amber:     #f59e0b;
    --teal:      #14b8a6;
    --rose:      #f43f5e;
    --green:     #10b981;
    --slate:     #94a3b8;
    --text:      #e2e8f0;
    --text-dim:  #64748b;
    --radius:    10px;
    --font:      'Sora', sans-serif;
    --mono:      'JetBrains Mono', monospace;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--navy) !important;
    color: var(--text) !important;
    font-family: var(--font) !important;
}
[data-testid="stSidebar"] {
    background: var(--navy-card) !important;
    border-right: 1px solid var(--navy-edge) !important;
}
[data-testid="stHeader"] { background: transparent !important; }

.sidebar-brand { display:flex; align-items:center; gap:12px; padding:8px 0 20px; border-bottom:1px solid var(--navy-edge); margin-bottom:20px; }
.sidebar-brand .icon { font-size:28px; background:linear-gradient(135deg,var(--amber),#fbbf24); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.sidebar-brand .title { font-size:15px; font-weight:700; letter-spacing:.5px; color:var(--text); }
.sidebar-brand .sub { font-size:10px; color:var(--text-dim); letter-spacing:1px; text-transform:uppercase; margin-top:1px; }

.status-chip { display:inline-flex; align-items:center; gap:6px; font-size:11px; font-weight:600; padding:4px 10px; border-radius:20px; letter-spacing:.4px; }
.status-ok  { background:rgba(16,185,129,.15); color:var(--green); border:1px solid rgba(16,185,129,.3); }
.status-err { background:rgba(244,63,94,.15);  color:var(--rose);  border:1px solid rgba(244,63,94,.3);  }

.stat-card { background:var(--navy-edge); border-radius:var(--radius); padding:16px; text-align:center; border:1px solid rgba(245,158,11,.15); margin:12px 0; }
.stat-card .num   { font-size:32px; font-weight:700; color:var(--amber); }
.stat-card .label { font-size:10px; color:var(--text-dim); text-transform:uppercase; letter-spacing:1px; margin-top:2px; }

.page-header { padding:4px 0 24px; border-bottom:1px solid var(--navy-edge); margin-bottom:24px; }
.page-header h1 { font-size:22px; font-weight:700; color:var(--text); margin:0 0 4px; }
.page-header p  { font-size:13px; color:var(--text-dim); margin:0; }

[data-testid="stFileUploader"] { border:2px dashed var(--navy-edge) !important; border-radius:var(--radius) !important; background:rgba(15,23,42,.5) !important; }
[data-testid="stFileUploader"]:hover { border-color:var(--amber) !important; }

[data-testid="stButton"] button[kind="primary"] {
    background:linear-gradient(135deg,var(--amber),#d97706) !important; color:#0a0f1e !important;
    border:none !important; font-weight:700 !important; font-family:var(--font) !important;
    letter-spacing:.3px !important; border-radius:8px !important; padding:10px 20px !important;
}
[data-testid="stButton"] button[kind="secondary"] {
    background:transparent !important; border:1px solid var(--navy-edge) !important;
    color:var(--slate) !important; font-family:var(--font) !important; border-radius:8px !important; font-size:12px !important;
}

[data-testid="stTabs"] [data-baseweb="tab-list"] { background:transparent !important; border-bottom:1px solid var(--navy-edge) !important; }
[data-testid="stTabs"] [data-baseweb="tab"] { background:transparent !important; color:var(--text-dim) !important; font-family:var(--font) !important; font-size:13px !important; font-weight:500 !important; padding:10px 20px !important; border-bottom:2px solid transparent !important; }
[data-testid="stTabs"] [aria-selected="true"] { color:var(--amber) !important; border-bottom-color:var(--amber) !important; }

.doc-card { background:var(--navy-card); border:1px solid var(--navy-edge); border-radius:var(--radius); padding:18px 22px; margin-bottom:12px; transition:border-color .2s; position:relative; overflow:hidden; }
.doc-card::before { content:''; position:absolute; left:0; top:0; bottom:0; width:3px; background:var(--amber); border-radius:3px 0 0 3px; }
.doc-card.owner::before { background:var(--green); }
.doc-card.related::before { background:var(--teal); }
.doc-card.meta::before { background:#8b5cf6; }

.badge { display:inline-block; font-size:10px; font-weight:600; padding:3px 9px; border-radius:20px; text-transform:uppercase; letter-spacing:.6px; margin-right:6px; margin-bottom:8px; font-family:var(--mono); }
.badge-type    { background:rgba(245,158,11,.15); color:var(--amber); border:1px solid rgba(245,158,11,.3); }
.badge-owner   { background:rgba(16,185,129,.12); color:var(--green); border:1px solid rgba(16,185,129,.25); }
.badge-related { background:rgba(20,184,166,.12); color:var(--teal);  border:1px solid rgba(20,184,166,.25); }
.badge-purple  { background:rgba(139,92,246,.12); color:#a78bfa;      border:1px solid rgba(139,92,246,.25); }
.badge-conf-high   { background:rgba(16,185,129,.1); color:var(--green); border:1px solid rgba(16,185,129,.2); }
.badge-conf-medium { background:rgba(245,158,11,.1); color:var(--amber); border:1px solid rgba(245,158,11,.2); }
.badge-conf-low    { background:rgba(244,63,94,.1);  color:var(--rose);  border:1px solid rgba(244,63,94,.2);  }

.meta-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; padding:6px 0; }
.meta-item { background:var(--navy); border-radius:8px; padding:10px 14px; border:1px solid var(--navy-edge); }
.meta-item .key { font-size:10px; color:var(--text-dim); text-transform:uppercase; letter-spacing:.8px; font-family:var(--mono); margin-bottom:4px; }
.meta-item .val { font-size:13px; color:var(--text); font-weight:500; word-break:break-all; }

.location-badge { display:inline-flex; align-items:center; gap:6px; padding:5px 12px; background:rgba(245,158,11,.08); border:1px solid rgba(245,158,11,.2); border-radius:6px; font-size:12px; font-family:var(--mono); color:var(--amber); margin:6px 0; }

.chunk-preview { background:var(--navy); border:1px solid var(--navy-edge); border-left:3px solid var(--teal); border-radius:6px; padding:12px 16px; font-size:12px; color:var(--slate); font-family:var(--mono); line-height:1.6; margin-top:8px; white-space:pre-wrap; word-break:break-word; }

.log-step { display:flex; align-items:flex-start; gap:10px; padding:8px 14px; border-radius:8px; margin-bottom:6px; font-size:13px; border-left:3px solid transparent; }
.log-step.running { background:rgba(245,158,11,.07); border-color:var(--amber); }
.log-step.ok      { background:rgba(16,185,129,.07); border-color:var(--green); }
.log-step.skip    { background:rgba(148,163,184,.07); border-color:var(--slate); }
.log-step.err     { background:rgba(244,63,94,.07);  border-color:var(--rose); }

[data-testid="stTextInput"] input { background:var(--navy-card) !important; border:1px solid var(--navy-edge) !important; color:var(--text) !important; font-family:var(--font) !important; border-radius:8px !important; font-size:14px !important; }
[data-testid="stTextInput"] input:focus { border-color:var(--amber) !important; box-shadow:0 0 0 3px rgba(245,158,11,.1) !important; }
[data-testid="stProgress"] > div > div > div { background:linear-gradient(90deg,var(--amber),var(--green)) !important; }
[data-testid="stExpander"] { background:var(--navy-card) !important; border:1px solid var(--navy-edge) !important; border-radius:var(--radius) !important; }
[data-testid="stExpander"] summary { color:var(--slate) !important; font-size:13px !important; }
[data-testid="stAlert"] { background:var(--navy-card) !important; border-radius:var(--radius) !important; border:1px solid var(--navy-edge) !important; }
hr { border-color:var(--navy-edge) !important; }

.empty-state { text-align:center; padding:60px 20px; color:var(--text-dim); }
.empty-state .icon { font-size:40px; margin-bottom:16px; opacity:.4; }
.empty-state p { font-size:14px; }

.setup-banner { background:linear-gradient(135deg,rgba(245,158,11,.08),rgba(20,184,166,.05)); border:1px solid rgba(245,158,11,.2); border-radius:var(--radius); padding:24px 28px; margin:40px auto; max-width:560px; }
.setup-banner h2 { font-size:18px; color:var(--amber); margin:0 0 8px; }
.setup-banner p  { font-size:13px; color:var(--text-dim); line-height:1.6; margin:0 0 16px; }
.setup-banner code { background:var(--navy-edge); padding:2px 8px; border-radius:4px; font-family:var(--mono); font-size:12px; color:var(--amber); }

.session-banner { display:flex; align-items:center; gap:10px; padding:8px 14px; background:rgba(16,185,129,.07); border:1px solid rgba(16,185,129,.2); border-radius:8px; font-size:12px; color:var(--green); margin-bottom:16px; }
</style>
""", unsafe_allow_html=True)


# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = str(BASE_DIR / "data" / "uploads")
CHROMA_DIR = str(BASE_DIR / "data" / "chroma_db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)


# ── Document type display map ────────────────────────────────────────────────
# Used to convert the LLM's machine-readable doc_type to a human-friendly label.
DOC_TYPE_MAP = {
    "aadhaar":           "Aadhaar Card",
    "pan_card":          "PAN Card",
    "passport":          "Passport",
    "voter_id":          "Voter ID",
    "driving_licence":   "Driving Licence",
    "national_id":       "National ID",
    "birth_certificate": "Birth Certificate",
    "bank_statement":    "Bank Statement",
    "invoice":           "Invoice",
    "utility_bill":      "Utility Bill",
    "salary_slip":       "Salary Slip",
    "other":             "Document",
}

# Maps doc_type to the broader business category shown on result cards.
DOC_CATEGORY_MAP = {
    "aadhaar":           "Identity Proof",
    "pan_card":          "Identity Proof",
    "passport":          "Identity Proof",
    "voter_id":          "Identity Proof",
    "driving_licence":   "Identity Proof",
    "national_id":       "Identity Proof",
    "birth_certificate": "Legal Document",
    "bank_statement":    "Financial Document",
    "invoice":           "Financial Document",
    "utility_bill":      "Address Proof",
    "salary_slip":       "Income Proof",
    "other":             "General Document",
}

# Ordered list of (metadata_key, display_label) pairs rendered in the
# "Full metadata" expander. Order here = visual order on screen.
META_FIELDS = [
    ("full_name",         "Full Name"),
    ("father_name",       "Father's Name"),
    ("mother_name",       "Mother's Name"),
    ("spouse_name",       "Spouse Name"),
    ("date_of_birth",     "Date of Birth"),
    ("gender",            "Gender"),
    ("blood_group",       "Blood Group"),
    ("id_number",         "ID Number"),
    ("issue_date",        "Issue Date"),
    ("expiry_date",       "Expiry Date"),
    ("issuing_authority", "Issued By"),
    ("issuing_country",   "Country"),
    ("issuing_state",     "State"),
    ("address",           "Full Address"),
    ("address_city",      "City"),
    ("address_district",  "District"),
    ("address_pincode",   "PIN Code"),
    ("nationality",       "Nationality"),
    ("account_number",    "Account No."),
    ("bank_name",         "Bank"),
    ("ifsc_code",         "IFSC Code"),
    ("document_category", "Document Category"),
    ("upload_timestamp",  "Indexed At"),
    ("match_location",    "Location in Document"),
    ("text_source",       "Extraction Method"),
    ("additional_info",   "Additional Info"),
]


# ── Display helpers ──────────────────────────────────────────────────────────

def doc_label(meta: dict) -> str:
    """Return the human-readable document type label, with safe fallback."""
    return (
        meta.get("doc_type_label")
        or DOC_TYPE_MAP.get(str(meta.get("doc_type", "")), "Document")
    )


def doc_category(meta: dict) -> str:
    """Return the document category, with safe fallback."""
    return (
        meta.get("document_category")
        or DOC_CATEGORY_MAP.get(str(meta.get("doc_type", "")), "General Document")
    )


def confidence_badge(conf: str) -> str:
    """Render a coloured confidence badge (high/medium/low)."""
    conf = str(conf).lower()
    cls  = f"badge-conf-{conf}" if conf in ("high", "medium", "low") else "badge-conf-low"
    return f'<span class="badge {cls}">⬤ {conf.upper()}</span>'


def _render_metadata(meta: dict):
    """Render the full-metadata grid inside a result expander."""
    items = []
    for field_key, field_label in META_FIELDS:
        val = str(meta.get(field_key, "") or "").strip()
        if val and val.lower() not in ("null", "none", ""):
            items.append((field_label, val))

    if not items:
        st.markdown('<div class="empty-state"><p>No metadata available.</p></div>', unsafe_allow_html=True)
        return

    cells = "".join(
        f'<div class="meta-item"><div class="key">{lbl}</div><div class="val">{val}</div></div>'
        for lbl, val in items
    )
    st.markdown(f'<div class="meta-grid">{cells}</div>', unsafe_allow_html=True)

    conf = meta.get("confidence", "")
    if conf:
        st.markdown(confidence_badge(conf), unsafe_allow_html=True)


def _location_display(location: str) -> str:
    """Render the 'Page N' / 'Section N' badge under a result card."""
    if not location:
        return ""
    return f'<div class="location-badge">📄 {location}</div>'


# ── Session state ────────────────────────────────────────────────────────────
# Streamlit re-runs the script on every interaction, so stateful values must
# live in st.session_state to survive across runs.
if "collection"     not in st.session_state: st.session_state.collection = None
if "ready"          not in st.session_state: st.session_state.ready = False
if "owner_results"  not in st.session_state: st.session_state.owner_results = None
if "owner_query"    not in st.session_state: st.session_state.owner_query = ""
if "meta_results"   not in st.session_state: st.session_state.meta_results = None
if "session_start"  not in st.session_state: st.session_state.session_start = datetime.utcnow().strftime("%H:%M UTC")


# ── API key + ChromaDB initialization ────────────────────────────────────────
_api_key = os.getenv("OPENAI_API_KEY", "").strip()

if _api_key and not st.session_state.ready:
    try:
        from utils.vector_store import get_store
        st.session_state.collection = get_store(CHROMA_DIR, _api_key)
        st.session_state.ready      = True
    except Exception:
        st.session_state.ready = False


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="icon">🪪</div>
        <div>
            <div class="title">KYC Search Engine</div>
            <div class="sub">Enterprise Document Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.ready:
        st.markdown('<span class="status-chip status-ok">● System Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-chip status-err">● Not Connected</span>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.session_state.ready:
        from utils.vector_store import document_count
        n = document_count(st.session_state.collection)
        session = st.session_state.session_start
        st.markdown(f"""
        <div class="stat-card">
            <div class="num">{n}</div>
            <div class="label">Documents This Session</div>
        </div>
        <div style="font-size:11px;color:#64748b;text-align:center;margin-top:-4px;">
            Session started {session} · Fresh DB ✓
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Supported Formats**")
    st.markdown("""
    <div style="font-size:12px;color:#64748b;line-height:2">
    📄 &nbsp;PDF (digital + scanned)<br>
    🖼️ &nbsp;JPG · PNG · WEBP · BMP · TIFF<br>
    📦 &nbsp;ZIP archive (PDFs &amp; images inside)
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Architecture**")
    st.markdown("""
    <div style="font-size:11px;color:#64748b;line-height:1.9">
    ✓ Session-isolated ChromaDB<br>
    ✓ Duplicate-safe ingestion<br>
    ✓ Metadata-first owner search<br>
    ✓ Multi-field metadata filter<br>
    ✓ Exact match location tracking
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Data stays local · Session resets on restart")


# ── Setup guard — block the rest of the UI until the API key is configured. ──
if not st.session_state.ready:
    st.markdown("""
    <div class="setup-banner">
        <h2>🔑 Setup Required</h2>
        <p>Create a <code>.env</code> file in the project root:</p>
        <p><code>OPENAI_API_KEY=sk-...</code></p>
        <p>Then restart: <code>streamlit run app.py</code></p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

collection = st.session_state.collection


# ═════════════════════════════════════════════════════════════════════════════
# TABS
# ═════════════════════════════════════════════════════════════════════════════
# Search tabs are hidden until at least one document has been processed —
# showing them empty would just be confusing.

from utils.vector_store import document_count as _document_count
_doc_count_for_tabs = _document_count(collection) if collection is not None else 0

if _doc_count_for_tabs > 0:
    tab_upload, tab_owner, tab_meta = st.tabs([
        "📤  Upload & Process",
        "🔍  Search by Owner Name",
        "🗂️  Search from Metadata",
    ])
else:
    # Single-tab layout — search tabs unlock after the first successful upload.
    (tab_upload,) = st.tabs(["📤  Upload & Process"])
    tab_owner = None
    tab_meta  = None


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD & PROCESS
# ═════════════════════════════════════════════════════════════════════════════

with tab_upload:
    st.markdown("""
    <div class="page-header">
        <h1>Upload & Process Documents</h1>
        <p>Supports PDF · Images (JPG/PNG/WEBP/BMP/TIFF) · ZIP archives.
           Each new session starts with a clean database — no stale data.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="session-banner">🔄 Fresh session — ChromaDB cleared at startup · '
        f'Started {st.session_state.session_start}</div>',
        unsafe_allow_html=True,
    )

    if _doc_count_for_tabs == 0:
        st.info(
            "🔒 The **Search by Owner Name** and **Search from Metadata** tabs "
            "will appear here once you upload and process at least one document.",
            icon="ℹ️",
        )

    # Streamlit's `type=` whitelist enforces the supported-formats restriction
    # at the browser level — non-matching files can't even be selected.
    uploaded_files = st.file_uploader(
        "Drop files here",
        type                  = ["pdf", "jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "zip"],
        accept_multiple_files = True,
        label_visibility      = "collapsed",
    )

    _, col_btn = st.columns([5, 1])
    process_btn = col_btn.button(
        "🚀 Process & Index",
        type                = "primary",
        disabled            = not uploaded_files,
        use_container_width = True,
    )

    if process_btn and uploaded_files:
        # Imports kept inside the click handler so a missing optional dep
        # only breaks the upload path, not the whole UI.
        from utils.extractor     import collect_files_from_upload, extract_file
        from utils.llm_extractor import (
            extract_from_image, extract_from_text,
            merge, sanitize_for_chroma, meta_to_text,
        )
        from utils.vector_store  import add_document

        client = OpenAI(api_key=_api_key)

        # Stage 1 — flatten all uploads into a unified list of {path, file_type, original_name}.
        # ZIPs are unpacked here; only PDF/image members survive the filter.
        all_files = []
        for uf in uploaded_files:
            all_files.extend(collect_files_from_upload(uf, UPLOAD_DIR))

        if not all_files:
            st.warning("No supported files found.")
            st.stop()

        st.markdown(
            f'<div style="font-size:13px;color:#94a3b8;margin-bottom:12px">'
            f'Processing <b style="color:#f59e0b">{len(all_files)}</b> document(s)…</div>',
            unsafe_allow_html=True,
        )

        progress = st.progress(0)
        log_box  = st.container()
        indexed  = 0
        skipped  = 0

        # Stage 2 — process each file in turn: extract → LLM-enrich → store.
        for idx, finfo in enumerate(all_files):
            path  = finfo["path"]
            ftype = finfo["file_type"]   # "pdf" or "image"
            fname = finfo["original_name"]

            placeholder = log_box.empty()
            placeholder.markdown(
                f'<div class="log-step running">⏳ &nbsp;<b>{fname}</b> [{ftype.upper()}]</div>',
                unsafe_allow_html=True,
            )

            try:
                # --- Extraction (text + page images) -----------------------
                extraction   = extract_file(path)
                text_content = extraction.get("text", "")
                page_images  = extraction.get("page_images", [])
                text_source  = extraction.get("text_source", "unknown")
                struct_meta  = extraction.get("structural_meta", {})

                # --- LLM metadata extraction -------------------------------
                # Run vision and (when we have it) text passes, then merge.
                # Image wins on conflicts — vision is more accurate for KYC.
                image_b64  = page_images[0] if page_images else None
                text_meta  = extract_from_text(client, text_content, fname) if text_content.strip() else {}
                image_meta = extract_from_image(client, image_b64, fname)   if image_b64 else {}
                metadata   = merge(text_meta, image_meta)

                # --- Enrich with structural / file-level metadata ----------
                metadata["source_file"]       = fname
                metadata["file_type"]         = ftype
                metadata["text_source"]       = text_source
                metadata["document_category"] = DOC_CATEGORY_MAP.get(
                    str(metadata.get("doc_type", "")), "General Document"
                )
                # Bring in any structural metadata not already filled by the LLM.
                for k, v in struct_meta.items():
                    if k not in metadata or not metadata.get(k):
                        metadata[k] = v

                clean_meta = sanitize_for_chroma(metadata)

                # If the document had no extractable text (e.g. pure image),
                # synthesize embeddable text from its metadata so vector
                # search still has something to anchor on.
                if not text_content.strip():
                    text_content = meta_to_text(clean_meta)

                # --- Store in ChromaDB -------------------------------------
                _, was_duplicate = add_document(collection, text_content, clean_meta)

                owner   = clean_meta.get("owner_name") or clean_meta.get("full_name") or "Unknown"
                doc_lbl = doc_label(clean_meta)
                cat     = doc_category(clean_meta)

                if was_duplicate:
                    skipped += 1
                    placeholder.markdown(
                        f'<div class="log-step skip">⏭️ &nbsp;<b>{fname}</b> — duplicate, skipped</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    indexed += 1
                    placeholder.markdown(
                        f'<div class="log-step ok">✅ &nbsp;<b>{fname}</b>'
                        f' → {doc_lbl} | {owner} | {cat}</div>',
                        unsafe_allow_html=True,
                    )

            except Exception as exc:
                placeholder.markdown(
                    f'<div class="log-step err">❌ &nbsp;<b>{fname}</b> — {exc}</div>',
                    unsafe_allow_html=True,
                )

            progress.progress((idx + 1) / len(all_files))

        msg = f"✅ {indexed} document(s) indexed."
        if skipped:
            msg += f" {skipped} duplicate(s) skipped."
        st.success(msg + " Switch to a Search tab to query them.")

        # First-successful-upload flow:
        # The tab list at the top of this script run was computed when the
        # collection was still empty, so the search tabs weren't rendered.
        # Trigger one rerun (guarded by a session flag to avoid an infinite
        # loop) so the tab list re-evaluates and the search tabs unlock.
        if indexed > 0 and not st.session_state.get("tabs_unlocked", False):
            st.session_state["tabs_unlocked"] = True
            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — SEARCH BY OWNER NAME
# ═════════════════════════════════════════════════════════════════════════════

if tab_owner is not None:
  with tab_owner:
      st.markdown("""
      <div class="page-header">
          <h1>Search by Owner Name</h1>
          <p>Searches <b>only</b> against the <code>owner_name</code> metadata field — not vector similarity.
             Fast, deterministic, and accurate even with millions of records.</p>
      </div>
      """, unsafe_allow_html=True)

      from utils.vector_store import search_by_owner_name, get_name_suggestions

      # ── Pre-widget state syncing ─────────────────────────────────────────
      # Streamlit forbids writing to a widget's session-state key after the
      # widget has already rendered on the current run. We use small
      # "next-run" signals that callbacks set, and apply them here BEFORE
      # the text input is constructed:
      #   owner_input_reset = True        → clear input on next run
      #   owner_input_set   = "<name>"    → preset input value on next run
      if st.session_state.pop("owner_input_reset", False):
          st.session_state["owner_search_input"] = ""
      if "owner_input_set" in st.session_state:
          st.session_state["owner_search_input"] = st.session_state.pop("owner_input_set")

      col_q, col_btn2 = st.columns([6, 1])
      with col_q:
          owner_query = st.text_input(
              "owner_search",
              key              = "owner_search_input",
              placeholder      = "Enter owner name e.g. Priya Sharma, John…",
              label_visibility = "collapsed",
          )
      with col_btn2:
          owner_btn = st.button("Search", type="primary", use_container_width=True, key="owner_search_btn")

      # Suggestion pills — shown as soon as the user has typed 2+ chars.
      if owner_query and len(owner_query.strip()) >= 2:
          suggestions = get_name_suggestions(collection, owner_query.strip(), max_suggestions=6)
          if suggestions:
              st.markdown(
                  '<div style="font-size:10px;color:#64748b;text-transform:uppercase;letter-spacing:.8px;margin:8px 0 6px;">Suggestions</div>',
                  unsafe_allow_html=True,
              )
              n_cols = min(len(suggestions), 4)
              sug_cols = st.columns(n_cols)
              for i, name in enumerate(suggestions[:4]):
                  with sug_cols[i % n_cols]:
                      if st.button(name, key=f"sug_o_{i}", use_container_width=True):
                          # Schedule the input update for next run, then rerun.
                          st.session_state.owner_input_set = name
                          st.session_state.owner_query     = name
                          st.session_state.owner_results   = search_by_owner_name(collection, name)
                          st.rerun()

      # Execute the search on Search-button click.
      if owner_btn and owner_query.strip():
          with st.spinner("Searching owner metadata…"):
              st.session_state.owner_results = search_by_owner_name(collection, owner_query.strip())
              st.session_state.owner_query   = owner_query.strip()

      # Render results.
      if st.session_state.owner_results is not None:
          results = st.session_state.owner_results
          qname   = st.session_state.owner_query

          if not results:
              st.markdown(
                  f'<div class="empty-state"><div class="icon">🔍</div>'
                  f'<p>No documents found for <b>{qname}</b>.<br>Try a partial name.</p></div>',
                  unsafe_allow_html=True,
              )
          else:
              st.markdown(
                  f'<div style="font-size:13px;color:#64748b;margin-bottom:16px">'
                  f'Found <b style="color:#f59e0b">{len(results)}</b> document(s) for '
                  f'<b style="color:#e2e8f0">{qname}</b></div>',
                  unsafe_allow_html=True,
              )

              for res in results:
                  meta     = res["metadata"]
                  lbl      = doc_label(meta)
                  cat      = doc_category(meta)
                  owner    = meta.get("owner_name") or meta.get("full_name") or "Unknown"
                  src      = meta.get("source_file", "")
                  location = res.get("match_location", "") or meta.get("match_location", "")
                  field    = res.get("matched_field", "owner_name")

                  st.markdown(f"""
                  <div class="doc-card owner">
                      <span class="badge badge-type">{lbl}</span>
                      <span class="badge badge-owner">Owner</span>
                      <span class="badge badge-purple">{cat}</span>
                      <div style="font-size:18px;font-weight:700;color:#e2e8f0;margin:8px 0 2px">{owner}</div>
                      <div style="font-size:12px;color:#64748b;margin-bottom:4px">📎 {src}</div>
                      <div style="font-size:11px;color:#64748b;font-family:var(--mono);">
                          Matched field: <span style="color:#f59e0b">{field}</span>
                      </div>
                      {_location_display(location)}
                  </div>
                  """, unsafe_allow_html=True)

                  with st.expander(f"📋 Full metadata — {lbl}"):
                      _render_metadata(meta)
                      st.markdown("<br>", unsafe_allow_html=True)
                      if st.button("🗑️ Remove document", key=f"del_o_{res['doc_group_id']}", type="secondary"):
                          from utils.vector_store import delete_document
                          n = delete_document(collection, res["doc_group_id"])
                          # Reset owner-search state so the next render
                          # starts from a clean slate.
                          st.session_state.owner_results     = None
                          st.session_state.owner_query       = ""
                          st.session_state.owner_input_reset = True
                          st.success(f"Deleted ({n} chunk(s)).")
                          st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — SEARCH FROM METADATA
# ═════════════════════════════════════════════════════════════════════════════

if tab_meta is not None:
  with tab_meta:
      st.markdown("""
      <div class="page-header">
          <h1>Search from Metadata</h1>
          <p>Pure keyword search across <b>every metadata field</b> of every indexed
             document — owner name, doc type, category, source file, address,
             dates, ID numbers, etc. Type any keyword (e.g. <code>Andheri</code>)
             and every document whose metadata contains it will appear.</p>
      </div>
      """, unsafe_allow_html=True)

      from utils.vector_store import search_metadata_keyword

      # Single keyword search bar.
      col_q, col_btn = st.columns([6, 1])
      with col_q:
          meta_keyword = st.text_input(
              "metadata_keyword_search",
              key              = "meta_keyword_input",
              placeholder      = "Type any keyword e.g. Andheri, passport, 2025…",
              label_visibility = "collapsed",
          )
      with col_btn:
          meta_btn = st.button("🔎 Search", type="primary", use_container_width=True, key="meta_search_btn")

      # Run the search on click. An empty keyword surfaces every document.
      if meta_btn:
          with st.spinner("Scanning metadata…"):
              st.session_state.meta_results = search_metadata_keyword(
                  collection,
                  keyword = meta_keyword.strip(),
              )

      # First visit to this tab — show every doc by default.
      if st.session_state.meta_results is None:
          st.session_state.meta_results = search_metadata_keyword(collection, keyword="")

      results = st.session_state.meta_results

      if not results:
          st.markdown(
              '<div class="empty-state"><div class="icon">🗂️</div>'
              '<p>No documents match this keyword.<br>Try a different term, or clear the search to see everything.</p></div>',
              unsafe_allow_html=True,
          )
      else:
          st.markdown(
              f'<div style="font-size:13px;color:#64748b;margin-bottom:16px">'
              f'Showing <b style="color:#f59e0b">{len(results)}</b> document(s)</div>',
              unsafe_allow_html=True,
          )

          for res in results:
              meta     = res["metadata"]
              location = res.get("match_location", "") or meta.get("match_location", "")
              preview  = res.get("chunk_preview", "")
              lbl      = doc_label(meta)
              cat      = doc_category(meta)
              owner    = meta.get("owner_name") or meta.get("full_name") or "Unknown"
              src      = meta.get("source_file", "")
              ftype    = meta.get("file_type", "").upper()
              ts       = meta.get("upload_timestamp", "")

              st.markdown(f"""
              <div class="doc-card meta">
                  <span class="badge badge-type">{lbl}</span>
                  <span class="badge badge-purple">{cat}</span>
                  <span class="badge" style="background:rgba(100,116,139,.1);color:var(--slate);border:1px solid rgba(100,116,139,.2);">{ftype}</span>
                  <div style="font-size:18px;font-weight:700;color:#e2e8f0;margin:8px 0 2px">{owner}</div>
                  <div style="font-size:12px;color:#64748b;margin-bottom:4px">📎 {src}</div>
                  {_location_display(location)}
              </div>
              """, unsafe_allow_html=True)

              with st.expander(f"🔬 Details & Evidence — {lbl}"):
                  col_a, col_b = st.columns([1, 1])
                  with col_a:
                      st.markdown("**📋 Metadata**")
                      _render_metadata(meta)
                  with col_b:
                      if preview:
                          st.markdown("**📜 Extracted Text Chunk**")
                          st.markdown(
                              f'<div class="chunk-preview">{preview}</div>',
                              unsafe_allow_html=True,
                          )
                      if location:
                          st.markdown(f"**📍 Match Location:** {location}")
                      if ts:
                          st.markdown(f"**🕐 Indexed At:** `{ts}`")

                  st.markdown("<br>", unsafe_allow_html=True)
                  if st.button("🗑️ Delete", key=f"del_m_{res['doc_group_id']}", type="secondary"):
                      from utils.vector_store import delete_document
                      delete_document(collection, res["doc_group_id"])
                      st.session_state.meta_results = None
                      st.success("Deleted.")
                      st.rerun()
