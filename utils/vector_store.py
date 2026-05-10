"""
vector_store.py — KYC Vector Store
===================================
Responsibilities:
  1. SESSION ISOLATION    — fresh ChromaDB collection on every app start.
  2. DUPLICATE DETECTION  — hash-based guard so the same document isn't
                            indexed twice in a session.
  3. OWNER-NAME SEARCH    — strict, first-token-anchored metadata lookup
                            (NO vector similarity — fast and deterministic).
  4. METADATA KEYWORD     — substring search across every metadata field.
  5. MATCH LOCATION       — page/section info attached to every chunk.
  6. UPLOAD TIMESTAMP     — every document tagged with ingestion time.
"""

import uuid
import hashlib
import re
from datetime import datetime
from typing import List, Dict, Any, Optional, Set, Tuple

import chromadb
from chromadb.utils import embedding_functions

from utils.llm_extractor import (
    are_names_equivalent,
    normalize_name,
    _normalize_str,
    _tokenize_name,
)


# ── Constants ────────────────────────────────────────────────────────────────
COLLECTION_NAME = "kyc_session"   # base name; UUID-suffixed per session
CHUNK_SIZE      = 900
CHUNK_OVERLAP   = 150


# ─────────────────────────────────────────────────────────────────────────────
# TEXT CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping windows so semantic search has continuity."""
    text = text.strip()
    if not text:
        return ["[No text content]"]

    chunks = []
    start  = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        next_start = end - overlap
        # Defensive: avoid an infinite loop if overlap >= size.
        if next_start <= start:
            break
        start = next_start
        if start >= len(text):
            break
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# SESSION-ISOLATED STORE INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def get_store(persist_dir: str, openai_api_key: str) -> chromadb.Collection:
    """
    Open ChromaDB and ALWAYS start with a fresh, empty collection.

    Why: every app restart should give the user a clean slate. Persisting
    embeddings across sessions causes stale-data contamination, cross-session
    leakage, and duplicate accumulation. We delete any prior session
    collections, then create a new collection whose name carries a UUID
    suffix so it can't collide with anything left over.
    """
    client = chromadb.PersistentClient(path=persist_dir)

    # Delete every prior kyc_session* collection on startup.
    try:
        for col in client.list_collections():
            name = col.name if hasattr(col, "name") else str(col)
            if "kyc_session" in name or "kyc_documents" in name:
                try:
                    client.delete_collection(name)
                except Exception:
                    pass
    except Exception:
        pass

    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key    = openai_api_key,
        model_name = "text-embedding-3-small",
    )

    # Unique-per-startup collection name.
    session_id = str(uuid.uuid4())[:8]
    col_name   = f"{COLLECTION_NAME}_{session_id}"

    return client.get_or_create_collection(
        name               = col_name,
        embedding_function = ef,
        metadata           = {"hnsw:space": "cosine"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# DUPLICATE DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _content_hash(text: str, metadata: Dict[str, Any]) -> str:
    """
    Generate a stable hash from document content + identity fields.
    Used to detect exact duplicates before ingestion.
    """
    owner = _normalize_str(str(metadata.get("owner_name", "") or metadata.get("full_name", "")))
    doc_t = str(metadata.get("doc_type", ""))
    src   = str(metadata.get("source_file", ""))
    payload = f"{text[:500]}|{owner}|{doc_t}|{src}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def is_duplicate(collection: chromadb.Collection, content_hash: str) -> bool:
    """Return True if a document with this content hash already exists."""
    if collection.count() == 0:
        return False
    try:
        result = collection.get(where={"content_hash": content_hash})
        return len(result.get("ids", [])) > 0
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# NAME CONTEXT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _build_name_context(meta: Dict[str, Any]) -> str:
    """
    Build a one-line "name context" string that is prepended to every chunk
    before embedding. Including names + doc type in each chunk helps the
    embedding capture identity even when the chunk text itself is generic
    (e.g. an address block).
    """
    parts = []
    for field, label in [
        ("owner_name",        "owner"),
        ("full_name",         "name"),
        ("father_name",       "father"),
        ("mother_name",       "mother"),
        ("spouse_name",       "spouse"),
        ("doc_type_label",    "doc"),
        ("document_category", "category"),
    ]:
        val = meta.get(field, "")
        if val and str(val).strip():
            parts.append(f"{label}: {val}")
    return " | ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# DOCUMENT INGESTION
# ─────────────────────────────────────────────────────────────────────────────

def add_document(
    collection: chromadb.Collection,
    text_content: str,
    metadata: Dict[str, Any],
    doc_id: Optional[str] = None,
) -> Tuple[str, bool]:
    """
    Chunk, embed, and store a document. Returns (doc_id, was_duplicate).

    Per-chunk metadata includes:
      - upload_timestamp   : when the document was ingested
      - content_hash       : duplicate-detection key
      - chunk_text_preview : first 200 chars of the chunk for UI display
      - match_location     : human-readable location (e.g. "Page 2")
    """
    # Stamp every chunk with the ingestion time.
    metadata["upload_timestamp"] = datetime.utcnow().isoformat()

    # Compute and embed the duplicate-detection hash so we can skip if seen.
    c_hash = _content_hash(text_content, metadata)
    metadata["content_hash"] = c_hash
    if is_duplicate(collection, c_hash):
        return c_hash, True   # short-circuit — skipped

    doc_id   = doc_id or str(uuid.uuid4())
    name_ctx = _build_name_context(metadata)
    chunks   = _chunk_text(text_content)

    ids, documents, metadatas = [], [], []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{doc_id}_chunk_{i}"
        ids.append(chunk_id)

        # Prepend name context so the embedding always carries identity info.
        documents.append(f"{name_ctx}\n\n{chunk}" if name_ctx else chunk)

        metadatas.append({
            **metadata,
            "doc_group_id":       doc_id,
            "chunk_index":        i,
            "total_chunks":       len(chunks),
            "chunk_text_preview": chunk[:200].replace("\n", " "),
            "match_location":     _infer_chunk_location(chunk, metadata, i),
        })

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return doc_id, False


def _infer_chunk_location(chunk: str, metadata: Dict[str, Any], chunk_idx: int) -> str:
    """
    Infer a human-readable location string from chunk content and metadata.
    Returns e.g. "Page 2" for PDFs, "Section N" as a generic fallback.
    """
    # Page markers inserted by the PDF extractor.
    page_match = re.search(r"\[Page\s+(\d+)\]", chunk)
    if page_match:
        return f"Page {page_match.group(1)}"

    # Format-aware fallbacks.
    if metadata.get("file_type") == "pdf":
        return f"Page ~{chunk_idx + 1}"

    return f"Section {chunk_idx + 1}"


# ─────────────────────────────────────────────────────────────────────────────
# OWNER-NAME SEARCH (METADATA-ONLY — no vector similarity)
# ─────────────────────────────────────────────────────────────────────────────

def search_by_owner_name(
    collection: chromadb.Collection,
    query_name: str,
) -> List[Dict[str, Any]]:
    """
    Search ONLY against the owner_name (or full_name) metadata field.

    Strict matching rule (first-token-anchored):
      The first token of the query MUST equal the first token of the owner's
      name (i.e. the first names must match), and every other query token
      must appear somewhere in the owner's name.

    Why so strict: without anchoring on the first token, typing "Devdas"
    returns every owner who happens to have "Devdas" as a middle name —
    e.g. "Mihir Devdas Pawar" — even though none of them is named Devdas.
    KYC owner lookup must be precise: "Devdas" should match only people
    actually named Devdas.

    Examples (query → owner → match?):
      "Devdas"             → "Mihir Devdas Pawar"  → NO   (first token differs)
      "Devdas"             → "Devdas Pawar"        → YES
      "Mihir"              → "Mihir Devdas Pawar"  → YES
      "Mihir Pawar"        → "Mihir Devdas Pawar"  → YES  (first matches, Pawar present)
      "Pawar"              → "Mihir Devdas Pawar"  → NO   (Pawar isn't the first name)
      "Mihir Devdas Pawar" → "Mihir Devdas Pawar"  → YES  (exact)

    Father / mother / spouse fields are NEVER searched here — only owner.
    """
    if collection.count() == 0 or not query_name.strip():
        return []

    query_toks = _tokenize_name(query_name)
    if not query_toks:
        return []

    results = []
    for doc in get_all_documents(collection):
        meta     = doc["metadata"]
        group_id = doc["doc_group_id"]

        owner = str(meta.get("owner_name", "") or meta.get("full_name", "") or "").strip()
        if not owner:
            continue

        owner_toks = _tokenize_name(owner)
        if not owner_toks:
            continue

        # Rule 1: first-token anchor — rejects mid-name substring matches.
        if query_toks[0] != owner_toks[0]:
            continue

        # Rule 2: every other query token must appear somewhere in the owner's
        # tokens (order-flexible, so "Mihir Pawar" matches "Mihir Devdas Pawar").
        owner_token_set = set(owner_toks)
        if not all(tok in owner_token_set for tok in query_toks[1:]):
            continue

        # Confidence: 1.0 for an exact token-set match, otherwise scale by
        # how much of the owner's name the query covers.
        if set(query_toks) == owner_token_set:
            score = 1.0
        else:
            score = 0.6 + 0.4 * (len(query_toks) / max(len(owner_toks), 1))

        results.append({
            "doc_group_id":   group_id,
            "metadata":       meta,
            "score":          score,
            "relationship":   "owner",
            "match_location": _get_best_chunk_location(collection, group_id),
            "matched_field":  "owner_name",
        })

    # Highest-confidence matches first.
    return sorted(results, key=lambda x: -x["score"])


def _get_best_chunk_location(collection: chromadb.Collection, doc_group_id: str) -> str:
    """Return the match_location from chunk 0 of a document, falling back to chunk 0 of metas."""
    try:
        result = collection.get(
            where   = {"doc_group_id": doc_group_id},
            include = ["metadatas"],
        )
        metas = result.get("metadatas", [])
        if metas:
            for m in metas:
                if m.get("chunk_index", 999) == 0:
                    return m.get("match_location", "")
            return metas[0].get("match_location", "")
    except Exception:
        pass
    return ""


def _get_chunk_preview(collection: chromadb.Collection, doc_group_id: str) -> str:
    """Return the chunk_text_preview from the earliest-indexed chunk of a document."""
    try:
        result = collection.get(
            where   = {"doc_group_id": doc_group_id},
            include = ["metadatas"],
        )
        metas = result.get("metadatas", [])
        for m in sorted(metas, key=lambda x: x.get("chunk_index", 999)):
            preview = m.get("chunk_text_preview", "")
            if preview:
                return preview
    except Exception:
        pass
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# METADATA KEYWORD SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def search_metadata_keyword(
    collection: chromadb.Collection,
    keyword: str,
) -> List[Dict[str, Any]]:
    """
    Pure keyword search across every metadata field of every document.

    A document is returned if `keyword` (case-insensitive substring) appears
    in ANY of its metadata field values — owner, doc type, address, dates,
    ID numbers, etc. An empty keyword returns every indexed document.

    Examples:
      "Andheri"   → every doc whose metadata mentions Andheri
      "passport"  → every passport-typed doc
      "2025"      → every doc with 2025 anywhere in its metadata
    """
    kw      = _normalize_str(keyword)
    results: List[Dict[str, Any]] = []

    for doc in get_all_documents(collection):
        meta     = doc["metadata"]
        group_id = doc["doc_group_id"]

        if kw:
            # Concatenate every metadata value into one searchable blob.
            blob_parts = [str(v) for v in meta.values() if v is not None]
            haystack   = _normalize_str(" ".join(blob_parts))
            if kw not in haystack:
                continue

        results.append({
            "doc_group_id":   group_id,
            "metadata":       meta,
            "match_location": _get_best_chunk_location(collection, group_id),
            "chunk_preview":  _get_chunk_preview(collection, group_id),
        })

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SUGGESTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def get_name_suggestions(
    collection: chromadb.Collection,
    prefix: str,
    max_suggestions: int = 8,
) -> List[str]:
    """
    Suggest OWNER names that match what the user has typed so far.

    Matching rule:
      A suggestion is shown only when the prefix matches the START of the
      owner's name — specifically, the owner's first-name token starts with
      the typed prefix, OR the prefix already spans multiple tokens that
      prefix-match the owner's tokens in order.

    This stays consistent with the strict owner search: typing "Devdas" will
    NOT suggest "Mihir Devdas Pawar" (Devdas isn't his first name), so we
    never offer a suggestion the search itself would reject.

    Equivalent name forms (e.g. "Abhijeet Pawar" vs "Abhijeet Devdas Pawar"
    for the same person across different docs) are collapsed to the longest
    / most-complete form so the user sees one canonical entry per person.
    """
    if collection.count() == 0 or not prefix.strip():
        return []

    prefix_toks = _tokenize_name(prefix)
    if not prefix_toks:
        return []

    # When the user has typed only one token with no trailing space, they're
    # mid-keystroke on the first name → use startswith on token 0. Otherwise
    # we treat the first N-1 tokens as fully typed (must match exactly) and
    # only the last typed token as a prefix to expand.
    typing_first_token = (len(prefix_toks) == 1 and not prefix.endswith(" "))

    # ── Step 1: collect raw owner-only candidates that prefix-match. ─────
    candidates: List[str] = []
    seen_norm:  Set[str]  = set()

    for doc in get_all_documents(collection):
        meta  = doc["metadata"]
        owner = str(meta.get("owner_name", "") or meta.get("full_name", "") or "").strip()
        if not owner or owner.lower() in ("null", "none"):
            continue

        owner_norm = _normalize_str(owner)
        if owner_norm in seen_norm:
            continue

        owner_toks = _tokenize_name(owner)
        if not owner_toks:
            continue

        if typing_first_token:
            # Single in-progress token → owner's first name must begin with it.
            if not owner_toks[0].startswith(prefix_toks[0]):
                continue
        else:
            # Multi-token query → first N-1 tokens must match owner's tokens
            # exactly, and the LAST typed token must be a prefix of one of
            # the owner's remaining tokens.
            n = len(prefix_toks)
            if n - 1 > len(owner_toks):
                continue
            if any(prefix_toks[i] != owner_toks[i] for i in range(n - 1)):
                continue
            last      = prefix_toks[-1]
            remaining = owner_toks[n - 1:]
            if not any(t.startswith(last) for t in remaining):
                continue

        seen_norm.add(owner_norm)
        candidates.append(normalize_name(owner))

    if not candidates:
        return []

    # ── Step 2: collapse equivalent names → keep only the longest form. ──
    candidates.sort(key=lambda n: -len(n.split()))

    canonical: List[str] = []
    for name in candidates:
        absorbed = False
        for i, kept in enumerate(canonical):
            is_eq, _ = are_names_equivalent(name, kept)
            if is_eq:
                # Replace the kept form if the new candidate is longer
                # (more complete) — e.g. prefer "Abhijeet Devdas Pawar"
                # over the shorter "Abhijeet Pawar".
                if len(name.split()) > len(kept.split()):
                    canonical[i] = name
                absorbed = True
                break
        if not absorbed:
            canonical.append(name)

    canonical.sort()
    return canonical[:max_suggestions]


# ─────────────────────────────────────────────────────────────────────────────
# CRUD OPERATIONS
# ─────────────────────────────────────────────────────────────────────────────

def get_all_documents(collection: chromadb.Collection) -> List[Dict[str, Any]]:
    """
    Return one entry per unique document (deduplicated by doc_group_id).
    For each document we keep the metadata from the lowest-indexed chunk —
    that one carries the most representative match_location.
    """
    if collection.count() == 0:
        return []

    data = collection.get(include=["metadatas"])
    seen: Dict[str, Dict] = {}

    for meta in data["metadatas"]:
        gid         = meta.get("doc_group_id", "unknown")
        chunk_index = meta.get("chunk_index", 999)
        if gid not in seen or chunk_index < seen[gid]["metadata"].get("chunk_index", 999):
            seen[gid] = {"doc_group_id": gid, "metadata": meta}

    return list(seen.values())


def delete_document(collection: chromadb.Collection, doc_group_id: str) -> int:
    """Delete every chunk belonging to a document. Returns the number deleted."""
    result = collection.get(where={"doc_group_id": doc_group_id})
    ids    = result.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def document_count(collection: chromadb.Collection) -> int:
    """Return the number of unique documents (not chunks) in the collection."""
    return len(get_all_documents(collection))
