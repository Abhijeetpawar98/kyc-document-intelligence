"""
llm_extractor.py — KYC Metadata Extraction via GPT-4o
======================================================
Responsibilities:
  - EXTRACTION    : send a document (image or text) to GPT-4o, get back a
                    structured JSON describing every visible KYC field.
  - NORMALIZATION : reconcile name variants ("Abhijeet Pawar" vs.
                    "Abhijeet Devdas Pawar") so they match as the same person.
  - MERGE         : combine the text-pass and image-pass results — image wins
                    on conflicts (vision is more accurate for scanned KYC docs).
  - SANITIZE      : convert the merged metadata into a ChromaDB-compatible
                    dict (only str/int/float/bool primitives allowed).
"""

import json
import re
import unicodedata
from typing import Dict, Any, List, Tuple
from openai import OpenAI


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────
# Sent as the "system" message to GPT-4o on every extraction call. Defining it
# as a module-level constant (rather than inline) makes it easy to version and
# review in isolation.

_SYSTEM_PROMPT = """You are an expert KYC (Know Your Customer) document analyst.
Your task: extract EVERY piece of information visible in the provided document
and return it as a single, complete JSON object.

CRITICAL RULES:
1. Return ONLY valid JSON — no markdown fences, no preamble, no explanation.
2. Use null for any field not present in the document.
3. NEVER hallucinate or invent values not visible in the document.
4. For Aadhaar cards: mask all but the last 4 digits (format: XXXX XXXX 1234).
5. Dates must be in DD/MM/YYYY format. If only year is visible, use 01/01/YYYY.
6. Extract ALL names, even those in secondary fields (father, mother, spouse).
7. For addresses: extract the COMPLETE address including PIN code if present.
8. For bank statements: extract account holder name, account number (masked: XXXXXXXX1234), bank name, IFSC, branch.
9. owner_name = the PRIMARY person this document belongs to (not a parent, unless this IS the parent's document).
10. Detect the document language and transliterate non-Latin names to English.

JSON SCHEMA (return all fields, use null if not found):
{
  "doc_type":           "<aadhaar|pan_card|passport|voter_id|driving_licence|national_id|birth_certificate|bank_statement|invoice|utility_bill|salary_slip|other>",
  "doc_type_label":     "<human-readable document name, e.g. 'Aadhaar Card'>",
  "owner_name":         "<full name of the primary document holder>",
  "full_name":          "<same as owner_name — always populate both>",
  "first_name":         "<first/given name only>",
  "last_name":          "<surname/family name only>",
  "middle_name":        "<middle name if present, else null>",
  "father_name":        "<father's full name if printed on document>",
  "mother_name":        "<mother's full name if printed on document>",
  "spouse_name":        "<spouse's full name if printed on document>",
  "date_of_birth":      "<DD/MM/YYYY>",
  "age":                "<numeric age if printed, else null>",
  "gender":             "<Male|Female|Other>",
  "id_number":          "<primary document ID: UID/PAN/Passport No./DL No. etc>",
  "id_number_masked":   "<same but with middle digits masked for display>",
  "issue_date":         "<DD/MM/YYYY>",
  "expiry_date":        "<DD/MM/YYYY>",
  "issuing_authority":  "<organisation or government body that issued this document>",
  "issuing_country":    "<full country name, e.g. India>",
  "issuing_state":      "<Indian state or province if applicable>",
  "address_line1":      "<door/flat/building>",
  "address_line2":      "<street/locality/area>",
  "address_city":       "<city or taluka>",
  "address_district":   "<district>",
  "address_state":      "<state>",
  "address_pincode":    "<6-digit PIN code>",
  "address":            "<full address as single string>",
  "nationality":        "<e.g. Indian>",
  "blood_group":        "<A+|B+|O+|AB+|A-|B-|O-|AB- or null>",
  "mrz_line1":          "<first MRZ line for passports, else null>",
  "mrz_line2":          "<second MRZ line for passports, else null>",
  "account_number":     "<bank account number, masked>",
  "bank_name":          "<full bank name>",
  "ifsc_code":          "<IFSC code if present>",
  "branch_name":        "<bank branch name>",
  "account_type":       "<Savings|Current|Salary|etc>",
  "invoice_number":     "<invoice/bill number>",
  "vendor_name":        "<vendor/company name on invoice>",
  "gstin":              "<GST identification number if present>",
  "pan_of_vendor":      "<PAN number of vendor if present>",
  "amount":             "<total amount with currency symbol>",
  "tax_amount":         "<tax/GST amount if present>",
  "additional_info":    "<any other relevant info not captured above>",
  "document_language":  "<English|Hindi|Marathi|etc>",
  "confidence":         "<high|medium|low — your confidence in the extraction>"
}"""


# ─────────────────────────────────────────────────────────────────────────────
# JSON PARSING
# ─────────────────────────────────────────────────────────────────────────────

def _parse_json_safe(raw: str) -> Dict[str, Any]:
    """
    Safely parse the LLM's JSON response.

    Despite the strict prompt, GPT-4o occasionally wraps output in ```json ... ```
    fences or adds a one-line preamble. We strip those artefacts before parsing
    so we always get back a usable dict — falling back to a low-confidence
    placeholder rather than crashing on a parse error.
    """
    # Strip ```json ... ``` or ``` ... ``` markdown fences.
    clean = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    # If the model added a preamble, jump to the first '{'.
    brace_start = clean.find("{")
    if brace_start > 0:
        clean = clean[brace_start:]

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {
            "error":        "JSON parse failed",
            "raw_response": raw[:500],   # first 500 chars kept for debugging
            "confidence":   "low",
        }


# ─────────────────────────────────────────────────────────────────────────────
# LLM EXTRACTION — PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def extract_from_image(client: OpenAI, image_b64: str, filename: str = "") -> Dict[str, Any]:
    """
    Run GPT-4o VISION on a base64-encoded image of a KYC document.

    Vision is generally more accurate than text extraction for scanned or
    photographed documents because it sees layout cues — logos, watermarks,
    stamps, and field positions — that pure text extraction loses.
    """
    hint_text = f"Filename hint: {filename}." if filename else ""

    response = client.chat.completions.create(
        model      = "gpt-4o",
        max_tokens = 1800,    # KYC schema has many fields → need generous budget
        messages   = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"{hint_text}\n\n"
                            "Carefully examine every part of this document image. "
                            "Extract ALL visible text and metadata. "
                            "Pay special attention to: names, ID numbers, dates, addresses, "
                            "and any watermarks or stamps that identify the issuing authority."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url":    f"data:image/jpeg;base64,{image_b64}",
                            "detail": "high",   # full-resolution analysis — costs more, worth it for KYC
                        },
                    },
                ],
            },
        ],
    )
    return _parse_json_safe(response.choices[0].message.content.strip())


def extract_from_text(
    client: OpenAI,
    text: str,
    filename: str = "",
    max_chars: int = 6000,
) -> Dict[str, Any]:
    """
    Run GPT-4o on plain text extracted from a digital PDF.

    Digital PDFs (e-Aadhaar, e-PAN, bank statements) carry embedded text that
    is 100% accurate — no OCR errors. Running a text-mode pass alongside the
    vision pass catches small-print fields that image compression can blur.

    The text is truncated to `max_chars` (~1500 tokens) to keep cost and
    latency predictable while preserving most document content.
    """
    truncated = text[:max_chars]
    if len(text) > max_chars:
        truncated += "\n\n[... document continues — extract what is visible above ...]"

    prompt = (
        f"Filename: {filename}\n\n"
        f"Document text (extracted from PDF):\n"
        f"{'=' * 60}\n"
        f"{truncated}\n"
        f"{'=' * 60}\n\n"
        "Extract ALL metadata from the above text. "
        "Note that text extraction sometimes loses formatting — "
        "use context clues to identify fields even if layout is broken."
    )

    response = client.chat.completions.create(
        model      = "gpt-4o",
        max_tokens = 1800,
        messages   = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
    )
    return _parse_json_safe(response.choices[0].message.content.strip())


# ─────────────────────────────────────────────────────────────────────────────
# NAME NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_str(s: str) -> str:
    """
    Normalize a string for COMPARISON purposes only (never for display).
    Steps: Unicode NFC → lowercase → strip → collapse internal whitespace.
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s.lower().strip())


def _tokenize_name(name: str) -> List[str]:
    """
    Split a name into tokens, dropping common Indian honorifics so they don't
    interfere with identity matching.
    Example: "Shri Abhijeet Pawar" → ["abhijeet", "pawar"]
    """
    HONORIFICS = {"shri", "smt", "mr", "mrs", "ms", "dr", "prof", "kumari", "late"}
    tokens = _normalize_str(name).split()
    return [t for t in tokens if t not in HONORIFICS]


def normalize_name(name: str) -> str:
    """
    Return the canonical DISPLAY form of a name: title-cased, single-spaced.
    Example: "  abhijeet  devdas PAWAR " → "Abhijeet Devdas Pawar"
    """
    if not name or not str(name).strip():
        return name
    return " ".join(w.capitalize() for w in str(name).strip().split())


def are_names_equivalent(name_a: str, name_b: str) -> Tuple[bool, float]:
    """
    Decide whether two name strings refer to the same person.

    Algorithm — name subset matching:
      Two names are equivalent when one's tokens are a subset of the other's.
      This handles the common KYC case where the same person appears as both
      "Abhijeet Pawar" and "Abhijeet Devdas Pawar".

    Returns (is_match, confidence) where confidence is in [0.0, 1.0].
    """
    if not name_a or not name_b:
        return False, 0.0

    tokens_a = set(_tokenize_name(name_a))
    tokens_b = set(_tokenize_name(name_b))

    if not tokens_a or not tokens_b:
        return False, 0.0

    # Exact set equality (order ignored).
    if tokens_a == tokens_b:
        return True, 1.0

    # Pick the smaller set and check if it's fully contained in the larger one.
    smaller, larger = (
        (tokens_a, tokens_b) if len(tokens_a) <= len(tokens_b)
        else (tokens_b, tokens_a)
    )
    overlap       = smaller & larger
    overlap_ratio = len(overlap) / len(smaller)

    # All tokens of the shorter name appear in the longer name.
    if overlap_ratio == 1.0:
        # Two-token-or-more matches are far less likely to be coincidental.
        confidence = 0.85 if len(smaller) >= 2 else 0.65
        return True, confidence

    # Partial overlap — at least 2 tokens match (e.g. first + last name).
    if len(overlap) >= 2 and overlap_ratio >= 0.6:
        return True, 0.55

    # A single shared token is almost always a coincidental surname collision.
    return False, overlap_ratio * 0.4


# ─────────────────────────────────────────────────────────────────────────────
# MERGE + SANITIZE
# ─────────────────────────────────────────────────────────────────────────────

def merge(text_meta: Dict, image_meta: Dict) -> Dict[str, Any]:
    """
    Merge text-pass and image-pass metadata into a single dict.

    Strategy:
      - Image (vision) value wins when both passes produced something.
      - When the image value is null/empty, the text value fills the gap.
      - Null sentinels (None, "", "null", "N/A", ...) never overwrite a real value.

    Post-processing:
      - Normalise the display form of every name field.
      - Keep owner_name and full_name in sync — UI code reads either.
    """
    NULL_SENTINELS = {None, "", "null", "None", "NONE", "N/A", "n/a"}

    merged   = {}
    all_keys = set(text_meta.keys()) | set(image_meta.keys())

    for key in all_keys:
        i_val = image_meta.get(key)
        t_val = text_meta.get(key)

        if i_val not in NULL_SENTINELS:
            merged[key] = i_val
        elif t_val not in NULL_SENTINELS:
            merged[key] = t_val
        else:
            merged[key] = None

    # Normalise display names.
    for field in ("owner_name", "full_name", "father_name", "mother_name", "spouse_name"):
        if merged.get(field):
            merged[field] = normalize_name(str(merged[field]))

    # Mirror owner_name ↔ full_name so neither is missing if the other exists.
    if merged.get("owner_name") and not merged.get("full_name"):
        merged["full_name"] = merged["owner_name"]
    elif merged.get("full_name") and not merged.get("owner_name"):
        merged["owner_name"] = merged["full_name"]

    return merged


def sanitize_for_chroma(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a metadata dict into ChromaDB-compatible primitives.

    ChromaDB only accepts str / int / float / bool as metadata values. Any
    None, list, dict, or custom object raises chromadb.errors.InvalidMetadataError,
    so we coerce everything here:
      - None / "null" / "N/A" → "" (empty string, which Chroma accepts)
      - list                  → comma-separated string
      - dict / object         → str(value)
      - already-primitive     → kept as-is
    """
    clean = {}
    for k, v in meta.items():
        if v is None or v in ("null", "None", "NONE", "", "N/A"):
            clean[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif isinstance(v, list):
            clean[k] = ", ".join(str(i) for i in v)
        else:
            clean[k] = str(v)
    return clean


def meta_to_text(meta: Dict[str, Any]) -> str:
    """
    Serialize a metadata dict as a plain-text paragraph for embedding.

    When a PDF has no extractable text (a fully-scanned doc), we still need
    *something* to embed — flattening the metadata into prose lets semantic
    search work on extracted fields.
    """
    # These fields are vector-store internals — not useful as embeddable content.
    skip = {"chunk_index", "total_chunks", "doc_group_id", "file_type", "source_file"}

    lines = []
    for k, v in meta.items():
        if k in skip:
            continue
        if v and str(v).strip():
            label = k.replace("_", " ").title()   # "date_of_birth" → "Date Of Birth"
            lines.append(f"{label}: {v}")
    return "\n".join(lines)
