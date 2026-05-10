# 🪪 KYC Document Search Engine

A production-grade Streamlit application for ingesting, indexing, and searching KYC (Know Your Customer) documents. Powered by GPT-4o vision for metadata extraction and ChromaDB for storage, with a strict-but-fast metadata-first search layer.

> **Privacy first** — every session starts with a clean database. Your documents never leave your machine except for the GPT-4o extraction call.

---

## ✨ Features

- **📤 Multi-format ingestion** — PDF, images (JPG/PNG/WEBP/BMP/TIFF), and ZIP archives containing the same.
- **🤖 GPT-4o extraction** — vision + text dual-pass pipeline pulls every visible KYC field (names, IDs, dates, addresses, bank details, etc.) into a structured JSON.
- **🔍 Strict owner search** — first-token-anchored name matching means typing `"Devdas"` won't surface `"Mihir Devdas Pawar"`. Precise by default.
- **🗂️ Metadata keyword search** — substring search across every metadata field of every indexed document (owner, doc type, address, dates, ID numbers).
- **🧠 Smart suggestions** — auto-complete pills as you type, with equivalent-name collapsing (`"Abhijeet Pawar"` and `"Abhijeet Devdas Pawar"` shown as one entry).
- **🔄 Session isolation** — fresh ChromaDB collection on every restart. No stale data, no cross-session leakage.
- **🛡️ Duplicate guard** — content-hash check skips re-indexing the same document twice.
- **📍 Match location tracking** — every result tells you which page or section the match came from.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         app.py (Streamlit UI)                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐    │
│  │  Upload &    │  │ Search by    │  │  Search from         │    │
│  │  Process     │  │ Owner Name   │  │  Metadata            │    │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘    │
└─────────┼─────────────────┼─────────────────────┼────────────────┘
          │                 │                     │
          ▼                 ▼                     ▼
   ┌────────────┐    ┌──────────────────────────────────┐
   │ extractor  │    │       vector_store               │
   │  • PDF     │    │  • Session-isolated ChromaDB     │
   │  • Image   │    │  • Owner-name strict search      │
   │  • ZIP     │    │  • Metadata keyword search       │
   └─────┬──────┘    │  • Suggestion engine             │
         │           └────────────┬─────────────────────┘
         │                        │
         ▼                        ▼
   ┌─────────────────────────────────────────┐
   │           llm_extractor (GPT-4o)        │
   │  • Vision pass + text pass + merge      │
   │  • Name normalization                   │
   │  • ChromaDB-safe sanitization           │
   └─────────────────────────────────────────┘
```

---

## 📋 Requirements

- **Python 3.10+**
- **OpenAI API key** (uses `gpt-4o` for extraction and `text-embedding-3-small` for embeddings)
- **Tesseract OCR** *(optional but recommended)* — enables OCR fallback for scanned PDFs
  - macOS: `brew install tesseract`
  - Ubuntu/Debian: `sudo apt install tesseract-ocr`
  - Windows: [download installer](https://github.com/UB-Mannheim/tesseract/wiki)

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/kyc-search-engine.git
cd kyc-search-engine
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your OpenAI API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

> ⚠️ The `.env` file is git-ignored — never commit it.

### 5. Run the app

```bash
streamlit run app.py
```

The app opens at [http://localhost:8501](http://localhost:8501).

---

## 📁 Project Structure

```
kyc-search-engine/
├── app.py                    # Streamlit UI — three tabs, design system, state mgmt
├── suppress_warnings.py      # Silences chatty deps (must import first)
├── requirements.txt          # Python dependencies
├── .env                      # OpenAI API key (git-ignored — create yourself)
├── .gitignore
├── README.md
├── data/                     # Runtime data (git-ignored)
│   ├── uploads/              # Uploaded files persist here for the session
│   └── chroma_db/            # ChromaDB persistence (wiped on every restart)
└── utils/
    ├── __init__.py
    ├── extractor.py          # PDF/image/ZIP extraction pipeline
    ├── llm_extractor.py      # GPT-4o vision + text extraction, name normalization
    └── vector_store.py       # ChromaDB storage, search, suggestions
```

---

## 📖 Usage Guide

### Tab 1 — Upload & Process

Drop one or more files into the uploader. Accepted formats:

| Type   | Extensions                                  |
|--------|---------------------------------------------|
| PDF    | `.pdf`                                      |
| Image  | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff` |
| ZIP    | `.zip` (contents filtered to PDFs/images)   |

Click **🚀 Process & Index**. For each file the app:

1. Extracts text (PyMuPDF → pdfplumber → OCR fallback chain for PDFs).
2. Renders page images at 200 DPI for the vision LLM.
3. Runs GPT-4o vision **and** text extraction passes.
4. Merges them (image wins on conflicts), sanitizes for ChromaDB, stores.

Search tabs unlock automatically after the first successful upload.

### Tab 2 — Search by Owner Name

Owner name search uses a **strict first-token-anchored** rule. The first token of your query must match the first token of the owner's name:

| Query                 | Owner                  | Match? |
|-----------------------|------------------------|--------|
| `Devdas`              | `Devdas Pawar`         | ✅     |
| `Devdas`              | `Mihir Devdas Pawar`   | ❌     |
| `Mihir`               | `Mihir Devdas Pawar`   | ✅     |
| `Mihir Pawar`         | `Mihir Devdas Pawar`   | ✅     |
| `Pawar`               | `Mihir Devdas Pawar`   | ❌     |
| `Mihir Devdas Pawar`  | `Mihir Devdas Pawar`   | ✅     |

Suggestion pills appear after typing 2+ characters.

### Tab 3 — Search from Metadata

Type any keyword. The app does a case-insensitive substring search across **every metadata field** of every document — owner name, doc type, address, dates, ID numbers, source filename, anything.

Examples:
- `Andheri` → every doc whose address contains "Andheri"
- `passport` → every passport-typed doc
- `2025` → every doc with `2025` anywhere in its metadata

An empty keyword surfaces every indexed document.

---

## 🔐 Privacy & Security

- **Local first** — all extracted text, embeddings, and ChromaDB data live on your local disk.
- **No persistence across sessions** — every app restart wipes the previous collection.
- **External calls** — only to OpenAI (`gpt-4o` for extraction, `text-embedding-3-small` for embeddings). No telemetry, no analytics.
- **PII handling** — Aadhaar and account numbers are masked in extraction (`XXXX XXXX 1234`) per the system prompt.

> ⚠️ **Do not commit** the `data/` folder — it's git-ignored, but always double-check before pushing.

---

## 🛠️ Tech Stack

| Layer            | Tool                                |
|------------------|-------------------------------------|
| UI               | Streamlit                           |
| LLM              | OpenAI GPT-4o (vision + text)       |
| Embeddings       | OpenAI `text-embedding-3-small`     |
| Vector store     | ChromaDB (persistent, local)        |
| PDF extraction   | PyMuPDF + pdfplumber                |
| OCR (fallback)   | Tesseract via `pytesseract`         |
| Image handling   | Pillow                              |

---

## ⚙️ Configuration

All paths and constants live at the top of their respective files:

| File                  | What's configurable                           |
|-----------------------|-----------------------------------------------|
| `app.py`              | `UPLOAD_DIR`, `CHROMA_DIR`, `DOC_TYPE_MAP`, `META_FIELDS` |
| `utils/vector_store.py` | `CHUNK_SIZE`, `CHUNK_OVERLAP`, `COLLECTION_NAME` |
| `utils/llm_extractor.py` | `_SYSTEM_PROMPT`, `max_chars` for text mode |

---

## 🐛 Troubleshooting

**"OPENAI_API_KEY not set" banner at startup**
→ Make sure `.env` exists in the project root and contains a valid key. Restart Streamlit after creating it.

**ChromaDB errors about metadata types**
→ Every metadata value passed to ChromaDB must be a primitive (str/int/float/bool). The `sanitize_for_chroma` helper handles this — make sure you're calling it before `add_document`.

**OCR not working on scanned PDFs**
→ Install Tesseract on your system (see [Requirements](#-requirements)) and `pip install pytesseract`. Without it the app falls back to whatever PyMuPDF/pdfplumber could extract.

**"Duplicate, skipped" on every file**
→ The duplicate guard hashes on text + owner + doc type + filename. If you intentionally want to re-index, restart the app (which wipes the collection) or rename the file.

---

## 📝 License

MIT — see [LICENSE](LICENSE) (add one before publishing if you don't have it).

---

## 🤝 Contributing

PRs welcome. For larger changes, open an issue first to discuss what you'd like to change.

---

## 🙏 Acknowledgments

- [OpenAI](https://openai.com) — GPT-4o and embedding models
- [ChromaDB](https://www.trychroma.com) — local vector storage
- [Streamlit](https://streamlit.io) — the UI framework
- [PyMuPDF](https://pymupdf.readthedocs.io) and [pdfplumber](https://github.com/jsvine/pdfplumber) — PDF extraction
