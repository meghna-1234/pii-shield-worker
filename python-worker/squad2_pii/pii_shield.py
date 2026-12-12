
import glob
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

try:
    from . import ner_layer
except ImportError:  # run as a script: python pii_shield.py ...
    import ner_layer

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

LOW_CONF = 0.60
VERSION = "2.0"
SCHEMA_VERSION = "1.0"
MASKED_REFERENCE_IMAGE = "masked_page_image"
DEFAULT_COORDINATE_SYSTEM = {
    "type": "normalized",
    "origin": "top_left",
    "units": "ratio_0_to_1",
    "reference_image": MASKED_REFERENCE_IMAGE,
    "geometry": "bounding_box_and_polygon",
}
GEOMETRY_FIELDS = ("x", "y", "width", "height", "polygon", "bounding_box")
IMAGE_PAD_PX = 6


# ---------------------------------------------------------------------------------------------
# Structured identifiers
# ---------------------------------------------------------------------------------------------
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


SEP = r"[ \-\.]?"
AADHAAR_12 = re.compile(rf"(?<!\d)\d{{4}}{SEP}\d{{4}}{SEP}\d{{4}}(?!\d)")
ABHA = re.compile(r"(?<!\d)\d{2}-\d{4}-\d{4}-\d{4}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+?91[\s\-]?|0)?([6-9]\d{4}[\s\-]?\d{5})(?!\d)")
LANDLINE = re.compile(r"(?<!\d)0\d{2,4}[\s\-]\d{6,8}(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
MRN = re.compile(r"(?i)\b(?:MRN|UHID)[\s\-:#]*\d+\b")
PIN = re.compile(r"(?<!\d)[1-9]\d{5}(?!\d)")
PIN_CONTEXT = re.compile(
    r"(?i)\b(?:address|pin(?:code)?|dist(?:rict)?|road|nagar|colony|village|marg|vihar|mp|m\.p|bhopal)\b")
CONFUSABLE = str.maketrans("OoIlSB", "001158")
NOISY_DIGITS = re.compile(r"(?<![A-Za-z0-9])[0-9OoIlSB][0-9OoIlSB \-]{8,18}[0-9OoIlSB](?![A-Za-z0-9])")
LONG_DIGITS = re.compile(r"(?<!\d)\d[\d \-]{8,}\d(?!\d)")
TITLE_NAME = re.compile(
    r"\b(?:Mr|Mrs|Ms|Smt|Shri|Master|Baby)\.?[ \t]+([A-Z][A-Za-z]+(?:[ \t]+[A-Z][A-Za-z]+){0,2})")
NAME_STOP = {"age", "sex", "gender", "mrn", "uhid", "dob", "mobile", "aadhaar", "address", "ref", "date",
             "admission", "discharge", "diagnosis", "procedure", "dr", "doctor", "consultant", "surgeon",
             "ward", "bed", "patient"}
DEMOGRAPHIC_WORDS = {"male", "female", "yrs", "yr", "years", "year", "old", "y", "o", "sex", "gender", "age"}
# A line that is only an age and/or gender ("62 Years / Female", "Female", "34/F", "48 yrs"). Never PII here.
DEMOGRAPHIC_LINE = re.compile(
    r"(?i)^\W*(?:\d{1,3}\s*(?:years?|yrs?|y)?\s*[/,]?\s*)?(?:male|female|other|m|f)?\W*(?:years?|yrs?)?\W*$")
KEEP_PREFIX = re.compile(r"(?i)^\s*(dr|doctor|prof)\b")

# ---------------------------------------------------------------------------------------------
# Label rules
# ---------------------------------------------------------------------------------------------
LABELS = [
    ("NAME", r"patient(?:'s|s)?\s*name|patient|name\s*of\s*(?:the\s*)?patient|pt\.?\s*name|name"
             r"|(?:father|mother|husband|wife|spouse|guardian|relative|attendant|nominee)(?:'s)?(?:\s*name)?"
             r"|s/o|d/o|w/o|c/o"),
    ("ADDRESS", r"(?:permanent|present|current|resi(?:dential)?|correspondence)?\s*address|addr\.?"),
    ("DOB", r"d\.?o\.?b\.?|date\s*of\s*birth|birth\s*date"),
    ("AADHAAR", r"aadhaar|aadhar|adhar|uid(?:ai)?"),
    ("PHONE", r"mobile|mob|phone|contact|tel(?:ephone)?|cell"),
    ("MRN", r"(?:medication|medical)\s*(?:/\s*(?:lab|mrn)\s*)?(?:no|number)|mrn|uhid|patient\s*id|ip\s*no|op\s*no"),
]
_TAIL = r"(?:\s*(?:number|no|card|#))?\.?"
LABEL_RES = [
    (kind, re.compile(rf"(?i)^(?P<lead>[ \t>*\-]*)(?P<lab>(?:{pat}){_TAIL})"
                      rf"(?P<sep>\s*[:：]\s*|\s+-\s+|\s+|)(?P<val>.*)$"))
    for kind, pat in LABELS]

OTHER_LABELS = re.compile(
    r"(?i)^\s*(age|sex|gender|ref\b|referred|admission|discharge|date|test|value|unit|reference|sample|doctor|"
    r"consultant|diagnosis|procedure|package|claim|bill|ward|bed|hospital|pathologist|checked|verified|"
    r"authori[sz]ed|result|remarks?|note|method|collection|report)")
MAX_ADDR_LINES = 3
# A postal-style line without any label (the OCR sometimes drops the "Address" cell): several commas plus
# a street / locality word, e.g. "B-12, Model Town, Station Road, Gwalior".
STREET_WORD = re.compile(
    r"(?i)\b(?:road|rd|nagar|marg|path|vihar|colony|chowk|street|st|lane|sector|mohalla|enclave|bazaar|"
    r"civil\s+lines|house\s+no|flat|plot\s+no|ward\s+no|apartments?|society|extension|puram|ganj|gali)\b")
NUMERIC_KINDS = ("AADHAAR", "PHONE", "MRN", "DOB")
NUMERIC_RUN = re.compile(r"[A-Za-z]{0,5}[\-#]?[+\d][\d \t\-,/+.]*\d|[A-Za-z]{0,5}[\-#]?\d")
_NEXT_FIELD = re.compile(r"\s{2,}|\s+(?=[A-Za-z/]{2,15}:)|\s+\|")


@dataclass
class Hit:
    start: int
    end: int
    kind: str
    rule: str


def _trim_value(val: str) -> str:
    m = _NEXT_FIELD.search(val)
    return val[:m.start()] if m else val


def _name_run_length(val: str, max_words: int = 5) -> int:
    """Length of the leading name in a colon-less field value: stops at the next field word
    ('Age', 'Sex', 'MRN', ...) or after ``max_words`` words, so 'Mrs. Sunita Sharma Age / Sex 62'
    yields 'Mrs. Sunita Sharma'."""
    end, words = 0, 0
    for m in re.finditer(r"[A-Za-z][A-Za-z.'\-]*", val):
        word = m.group().lower().rstrip(".")
        if word in NAME_STOP or word in DEMOGRAPHIC_WORDS or words >= max_words or val[end:m.start()].strip():
            break
        end, words = m.end(), words + 1
    return end


def _is_label_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if OTHER_LABELS.match(s):
        return True
    for _, rx in LABEL_RES:
        m = rx.match(s)
        if m and not m.group("val").strip():
            return True
    return False


def _line_starts(lines):
    pos, starts = 0, []
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    return starts


def _label_hits(text: str) -> list[Hit]:
    hits, lines = [], text.split("\n")
    starts = _line_starts(lines)
    for i, ln in enumerate(lines):
        for kind, rx in LABEL_RES:
            m = rx.match(ln)
            if not m:
                continue
            val, sep = m.group("val"), m.group("sep")
            has_colon = ":" in sep or "：" in sep or "-" in sep
            if val.strip():
                numeric_field = kind in NUMERIC_KINDS
                # Table-style forms have no colon ("Permanent Address   Mahaveer Path, ..."). An explicit
                # "name"/"address" label followed by whitespace is still a field label.
                explicit_field = bool(sep) and (kind == "ADDRESS" or "name" in m.group("lab").lower())
                if not (has_colon or explicit_field
                        or (numeric_field and re.match(r"[\dA-Za-z+]", val) and re.search(r"\d", val))):
                    continue
                if KEEP_PREFIX.match(val):
                    break
                vs = starts[i] + m.start("val")
                val = _trim_value(val)
                ve = vs + len(val.rstrip())
                if numeric_field:
                    run = NUMERIC_RUN.match(val)
                    if run:
                        ve = vs + run.end()
                elif kind == "NAME":
                    # stop at the next field / age / gender; fail closed (keep the whole value) if no run
                    ve = vs + (_name_run_length(val) or len(val.rstrip()))
                if ve > vs:
                    hits.append(Hit(vs, ve, kind, f"label_{kind.lower()}"))
                break

            n_lines = MAX_ADDR_LINES if kind == "ADDRESS" else 1
            j, taken = i + 1, 0
            while j < len(lines) and taken < n_lines:
                nxt = lines[j]
                if not nxt.strip():
                    j += 1
                    continue
                if _is_label_line(nxt) or KEEP_PREFIX.match(nxt):
                    break
                if DEMOGRAPHIC_LINE.match(nxt):      # age / sex value cell: keep it, look at the next line
                    j += 1
                    continue
                s0 = starts[j] + (len(nxt) - len(nxt.lstrip()))
                hits.append(Hit(s0, starts[j] + len(nxt.rstrip()), kind, f"label_{kind.lower()}_nextline"))
                taken += 1
                j += 1
            break
    return hits


# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------
def _pattern_hits(text: str, strict: bool) -> list[Hit]:
    hits = []
    for m in AADHAAR_12.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        hits.append(Hit(m.start(), m.end(), "AADHAAR",
                        "aadhaar_12digit_verhoeff" if verhoeff_ok(digits) else "aadhaar_12digit"))
    for m in ABHA.finditer(text):
        hits.append(Hit(m.start(), m.end(), "ABHA_ID", "abha_14digit"))
    for m in PHONE.finditer(text):
        hits.append(Hit(m.start(), m.end(), "PHONE", "indian_mobile"))
    for m in LANDLINE.finditer(text):
        hits.append(Hit(m.start(), m.end(), "PHONE", "landline_std"))
    for m in NOISY_DIGITS.finditer(text):
        raw = m.group()
        norm = raw.translate(CONFUSABLE).replace(" ", "").replace("-", "")
        if (sum(c.isdigit() for c in raw) >= 6 and norm.isdigit()
                and len(norm) in (10, 12, 14) and norm[0] in "23456789"):
            hits.append(Hit(m.start(), m.end(), "NUMERIC_ID", "ocr_confusable_digits"))
    for m in EMAIL.finditer(text):
        hits.append(Hit(m.start(), m.end(), "EMAIL", "email"))
    for m in PAN.finditer(text):
        hits.append(Hit(m.start(), m.end(), "PAN", "pan"))
    for m in MRN.finditer(text):
        hits.append(Hit(m.start(), m.end(), "MRN", "mrn_pattern"))
    for m in TITLE_NAME.finditer(text):
        end = m.start(1)
        for w in re.finditer(r"[A-Za-z]+", m.group(1)):
            if w.group().lower() in NAME_STOP:
                break
            end = m.start(1) + w.end()
        if end > m.start(1):
            hits.append(Hit(m.start(1), end, "NAME", "title_name"))
    for m in PIN.finditer(text):
        if PIN_CONTEXT.search(text[max(0, m.start() - 80):m.start()]):
            hits.append(Hit(m.start(), m.end(), "PIN", "pin_with_address_context"))
    if strict:
        for m in LONG_DIGITS.finditer(text):
            if len(re.sub(r"\D", "", m.group())) >= 10:
                hits.append(Hit(m.start(), m.end(), "NUMERIC_ID", "strict_long_digits"))
    return hits


def _address_line_hits(text: str) -> list[Hit]:
    hits, pos = [], 0
    for line in text.split("\n"):
        body = line.strip()
        if body.count(",") >= 2 and STREET_WORD.search(body) and not KEEP_PREFIX.match(body):
            start = pos + (len(line) - len(line.lstrip()))
            hits.append(Hit(start, start + len(body), "ADDRESS", "address_street_pattern"))
        pos += len(line) + 1
    return hits


def _ner_hits(text: str) -> list[Hit]:
    return [Hit(e.start, e.end, e.kind, e.rule) for e in ner_layer.detect_entities(text)]


def _drop_facility_contacts(text: str, hits: list[Hit]) -> list[Hit]:
    """Hospital / lab letterhead contact details (phone, PIN, e-mail, place names in the first lines,
    above the first patient identifier) are not personal data and stay visible. If no patient identifier
    is found, nothing is treated as letterhead and everything is masked (safe default)."""
    ident = [h.start for h in hits
             if h.kind in ("NAME", "AADHAAR", "MRN", "DOB") and not h.rule.startswith("ner_")]
    if not ident:
        return hits
    head_end = text.rfind("\n", 0, min(ident)) + 1
    pos = 0
    for _ in range(8):
        nl = text.find("\n", pos)
        if nl == -1:
            pos = len(text)
            break
        pos = nl + 1
    head_end = min(head_end, pos)
    exempt_rules = ("ocr_confusable_digits", "ner_location", "gazetteer_location", "address_street_pattern")
    return [h for h in hits
            if not (h.end <= head_end and not h.rule.endswith("_nextline")
                    and (h.kind in ("PHONE", "PIN", "EMAIL") or h.rule in exempt_rules))]


def detect_hits(text: str, strict: bool = False) -> list[Hit]:
    """All raw (unmerged) hits for one page of text."""
    hits = _label_hits(text) + _pattern_hits(text, strict) + _address_line_hits(text) + _ner_hits(text)
    return _drop_facility_contacts(text, hits)


_NAME_SOURCES = ("label_name", "title_name")   # NER-only names are not propagated: false ones would spread


def collect_names(text: str, hits: list[Hit]) -> set[str]:
    """Name tokens found by label/title rules, used to catch later mentions ('Mr. Sharma ...').
    NER-only names are deliberately excluded: propagating a false positive would mask clinical words."""
    stop = NAME_STOP | {"dr", "mr", "mrs", "ms", "smt", "shri", "master", "baby"}
    names = set()
    for h in hits:
        if h.kind != "NAME" or not h.rule.startswith(_NAME_SOURCES):
            continue
        for tok in re.findall(r"[A-Za-z]{3,}", text[h.start:h.end]):
            if tok.lower() not in stop:
                names.add(tok.lower())
    return names


def propagate_names(text: str, names: set[str]) -> list[Hit]:
    """Mask every whole-word occurrence of a known name token."""
    if not names:
        return []
    rx = re.compile(r"(?<![A-Za-z])(?:" + "|".join(sorted(map(re.escape, names), key=len, reverse=True))
                    + r")(?![A-Za-z])", re.IGNORECASE)
    return [Hit(m.start(), m.end(), "NAME", "name_propagation") for m in rx.finditer(text)]


def merge_hits(hits: list[Hit]) -> list[Hit]:
    """Resolve overlaps: earliest, longest span wins; overlapping spans are fused."""
    out: list[Hit] = []
    for h in sorted(hits, key=lambda h: (h.start, -(h.end - h.start))):
        if out and h.start < out[-1].end:
            out[-1].end = max(out[-1].end, h.end)
            continue
        out.append(Hit(h.start, h.end, h.kind, h.rule))
    return out


def render(text: str, hits: list[Hit], lo: int = 0, hi: Optional[int] = None) -> str:
    """text[lo:hi] with every overlapping hit replaced by its placeholder (hits are clipped to the range)."""
    hi = len(text) if hi is None else hi
    parts, last = [], lo
    for h in hits:
        if h.end <= lo or h.start >= hi:
            continue
        parts.append(text[last:max(h.start, lo)])
        parts.append(f"[{h.kind}]")
        last = min(h.end, hi)
    parts.append(text[last:hi])
    return "".join(parts)


def _log_entry(h: Hit) -> dict:
    return {"type": h.kind, "rule": h.rule, "start": h.start, "end": h.end,
            "length": h.end - h.start, "placeholder": f"[{h.kind}]"}


def mask_text(text: str, strict: bool = False, known_names=()):
    """Return (masked_text, log_entries). Offsets in the log refer to the ORIGINAL text."""
    base = detect_hits(text, strict)
    hits = merge_hits(base + propagate_names(text, set(known_names) | collect_names(text, base)))
    return render(text, hits), [_log_entry(h) for h in hits]


# ---------------------------------------------------------------------------------------------
# Reading Reader (OCR) pages
# ---------------------------------------------------------------------------------------------
def _first(d, keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


def _is_hold(status) -> bool:
    s = str(status or "").upper()
    return "RFI" in s or "RESCAN" in s


@dataclass
class PageInput:
    text: str = ""
    spans: list = field(default_factory=list)      # (start, end, block_id) of released blocks, in text
    confidence: Optional[float] = None
    held: bool = False
    hold_reasons: list = field(default_factory=list)
    blocks: list = field(default_factory=list)     # every Reader block dict, released or not
    width_px: Optional[int] = None
    height_px: Optional[int] = None


def _read_page(pg, doc_conf, doc_status=None) -> PageInput:
    """Normalise one Reader page. A held page still yields its text (so counts exist); the caller
    withholds it from the output. Only an all-pages hold at document level holds every page; a partial
    rescan is decided page by page through ``page_action``."""
    if isinstance(pg, str):
        return PageInput(text=pg, confidence=doc_conf)
    blocks = pg.get("text_blocks")
    if blocks is None:
        text = _first(pg, ["text", "ocr_text", "content", "raw_text"])
        if text is None and "words" in pg:
            text = " ".join(str(_first(w, ["text", "word"], "")) for w in pg["words"])
        return PageInput(text=text or "",
                         confidence=_first(pg, ["confidence", "avg_confidence", "ocr_confidence"], doc_conf))

    held = _is_hold(pg.get("page_action")) or str(doc_status or "").upper() == "RFI_RESCAN_REQUIRED"
    pieces, spans, confs, pos = [], [], [], 0
    for b in blocks:
        if held:
            val = b.get("raw_text")
        elif b.get("blocked_downstream"):
            continue
        else:
            val = b.get("downstream_value")
        if val is None:
            continue
        spans.append((pos, pos + len(val), b.get("block_id")))
        pieces.append(val)
        pos += len(val) + 1
        if b.get("calibrated_confidence") is not None:
            confs.append(float(b["calibrated_confidence"]))
    return PageInput(text="\n".join(pieces), spans=spans, confidence=min(confs) if confs else None,
                     held=held, hold_reasons=list(pg.get("rfi_reasons") or []), blocks=list(blocks),
                     width_px=pg.get("image_width_px"), height_px=pg.get("image_height_px"))


def _case_id(doc):
    """'Patient_01' from a path like .../Patient_01_Sunita_Sharma/docs/x.json. Never includes the name."""
    m = re.search(r"Patient[_ ]?(\d+)", str(doc.get("_case_hint") or doc.get("case_id") or ""))
    return f"Patient_{m.group(1)}" if m else None


# ---------------------------------------------------------------------------------------------
# Evidence blocks (coordinates preserved from the Reader)
# ---------------------------------------------------------------------------------------------
def _build_text_blocks(page: PageInput, text: str, hits: list[Hit]):
    """Per-block masked text with the Reader's geometry carried through untouched.

    Returns (text_blocks, masked_page_text). Released blocks carry masked
    text and an offset into ``masked_page_text``; blocks the Reader withheld carry geometry only and are
    always painted over in the image. Offsets are exact because the page text is the released blocks
    joined by newlines and no hit ever crosses a newline.
    """
    span_of = {bid: (s, t) for s, t, bid in page.spans}
    out, pieces, cursor = [], [], 0
    for b in page.blocks:
        bid = b.get("block_id")
        entry = {"block_id": bid, "evidence_id": b.get("evidence_id")}
        entry.update({k: b.get(k) for k in GEOMETRY_FIELDS})
        if bid in span_of:
            lo, hi = span_of[bid]
            kinds = sorted({h.kind for h in hits if h.start < hi and h.end > lo})
            piece = render(text, hits, lo, hi)
            entry.update(released=True, text=piece, redacted=bool(kinds), redaction_types=kinds,
                         masked_text_span=[cursor, cursor + len(piece)])
            pieces.append(piece)
            cursor += len(piece) + 1
        else:
            entry.update(released=False, text=None, redacted=True, redaction_types=[],
                         masked_text_span=None, withheld_reason="BLOCKED_BY_READER")
        out.append(entry)
    return out, "\n".join(pieces)


# ---------------------------------------------------------------------------------------------
# Image masking
# ---------------------------------------------------------------------------------------------
def _resolve_image_path(doc: dict, page_num: int, page_dict=None):
    """Find the preprocessed page image: the page's own path, then siblings of the OCR JSON."""
    candidates = []
    if isinstance(page_dict, dict):
        p = page_dict.get("preprocessed_image_path")
        if p:
            candidates += [p, os.path.basename(p)]

    doc_id = _first(doc, ["document_id", "doc_id", "id"], "")
    names = [f"{doc_id}_p{page_num}_clean.png", f"{doc_id}_p{page_num}.png",
             f"{doc_id}.png", f"{doc_id}_page{page_num}.png"]
    src = _first(doc, ["source_file", "file", "filename", "source", "image"])
    if src:
        stem = os.path.splitext(os.path.basename(src))[0]
        names += [f"{stem}_p{page_num}_clean.png", f"{stem}_p{page_num}.png", f"{stem}.png"]

    hint = doc.get("_case_hint") or ""
    if hint:
        ocr_dir = os.path.dirname(os.path.abspath(hint))
        parent = os.path.dirname(ocr_dir)
        grand = os.path.dirname(parent)
        dirs = [ocr_dir, os.path.join(parent, "preprocessed"), os.path.join(parent, "images"), parent]
        if grand:
            dirs.append(os.path.join(grand, "preprocessed"))
        candidates += [os.path.join(d, n) for d in dirs for n in names]

    return next((c for c in dict.fromkeys(candidates) if c and os.path.isfile(c)), None)


def _pixel_box(bbox, size, pad=IMAGE_PAD_PX):
    """[[x,y],...] pixel polygon -> padded (x0, y0, x1, y1) clamped to the image, or None."""
    pts = [(float(p[0]), float(p[1])) for p in (bbox or [])
           if isinstance(p, (list, tuple)) and len(p) >= 2]
    if not pts:
        return None
    xs, ys = zip(*pts)
    w, h = size
    return (max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad)),
            min(w, int(max(xs) + pad)), min(h, int(max(ys) + pad)))


def redact_image(image_path: str, boxes: list, out_path: str, expected_size=None, fill=(0, 0, 0)) -> str:
    """Paint every pixel box black and save. Returns "MASKED" or a reason the image was NOT released.
    The output has exactly the input's pixel size, so Reader coordinates stay valid."""
    if not HAS_PIL:
        return "NOT_RELEASED_NO_PILLOW"
    if not image_path or not os.path.isfile(image_path):
        return "NO_IMAGE"
    try:
        with Image.open(image_path) as src:
            img = src.convert("RGB")
        if expected_size and tuple(expected_size) != img.size:
            print(f"  [warn] {image_path}: image is {img.size}, Reader reported {tuple(expected_size)}; "
                  "image not released", file=sys.stderr)
            return "NOT_RELEASED_SIZE_MISMATCH"
        draw = ImageDraw.Draw(img)
        for box in boxes:
            draw.rectangle(_pixel_box(box, img.size), fill=fill)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        img.save(out_path)
        return "MASKED"
    except OSError as exc:
        print(f"  [warn] image redaction failed for {image_path}: {exc}", file=sys.stderr)
        return "NOT_RELEASED_ERROR"


def _boxes_to_paint(text_blocks: list):
    """Pixel polygons to black out, or None if any block that must be hidden has no geometry (in which
    case the image cannot be released safely)."""
    boxes = []
    for b in text_blocks:
        if b["released"] and not b["redacted"]:
            continue
        if not b.get("bounding_box"):
            return None
        boxes.append(b["bounding_box"])
    return boxes


def tesseract_ocr_text(image_path: str) -> str:
    """Default OCR for the residual check: the Tesseract CLI in sparse-text mode (finds scattered text).
    In production pass the Reader's PaddleOCR engine instead (see db_runner)."""
    import subprocess
    out = subprocess.run(["tesseract", image_path, "-", "--psm", "11"], capture_output=True, text=True,
                         timeout=120, check=False)
    return out.stdout


def _squash(s: str) -> str:
    return re.sub(r"[\s\-]+", "", s).lower()


def residual_pii(masked_image_path: str, kept_texts: list, ocr_fn, known_names=()) -> int:
    """Independent check on the finished image: OCR it again and count sensitive spans that are still
    legible and are not text we deliberately left visible. Returns the number of residual spans
    (values are never returned or logged).

    Built for precision so it is not switched off: it uses identifier patterns, label rules, the place
    list, and the patient name tokens this document is already known to contain. The statistical NER
    model is not used here, because it also tags harmless words ("Lens Thickness") when re-reading."""
    seen = ocr_fn(masked_image_path) or ""
    kept_squashed = _squash(" ".join(kept_texts))
    kept_words = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", " ".join(kept_texts))}
    hits = [h for h in detect_hits(seen) if not h.rule.startswith("ner_")]
    hits += propagate_names(seen, set(known_names))
    residual = 0
    for h in merge_hits(hits):
        surface = seen[h.start:h.end]
        if sum(c.isalnum() for c in surface) < 3:        # table borders / bars read as '|__|', '—'
            continue
        if _squash(surface) in kept_squashed:
            continue
        words = re.findall(r"[A-Za-z]{3,}", surface)
        if h.kind == "ADDRESS" and words and all(w.lower() in kept_words for w in words):
            continue
        residual += 1
    return residual


def _mask_page_image(doc, pno, pg, page: PageInput, text_blocks, image_out_dir, verify_ocr=None,
                     known_names=()):
    """Returns (status, file_name_or_None). With ``verify_ocr`` the finished image is re-read and is
    withheld (file deleted) if sensitive text is still legible, e.g. text the OCR never detected."""
    if not page.blocks:
        return "NOT_RELEASED_NO_GEOMETRY", None
    src_img = _resolve_image_path(doc, pno, pg if isinstance(pg, dict) else None)
    if not src_img:
        print(f"  [warn] no image found for {doc.get('document_id')} page {pno}", file=sys.stderr)
        return "NO_IMAGE", None
    boxes = _boxes_to_paint(text_blocks)
    if boxes is None:
        return "NOT_RELEASED_MISSING_GEOMETRY", None
    doc_id = _first(doc, ["document_id", "doc_id", "id"], "unknown")
    name = f"{doc_id}_p{pno}_masked.png"
    expected = (page.width_px, page.height_px) if page.width_px and page.height_px else None
    out_path = os.path.join(image_out_dir, name)
    status = redact_image(src_img, boxes, out_path, expected)
    if status == "MASKED" and verify_ocr is not None:
        kept = [b["text"] for b in text_blocks if b["released"] and not b["redacted"]]
        try:
            leftover = residual_pii(out_path, kept, verify_ocr, known_names)
        except Exception as exc:       # a failing verifier must never release an unchecked image
            print(f"  [warn] residual check failed for {name}: {exc}", file=sys.stderr)
            leftover = -1
        if leftover != 0:
            os.remove(out_path)
            return ("NOT_RELEASED_VERIFY_ERROR" if leftover < 0 else "NOT_RELEASED_RESIDUAL_PII"), None
    return status, (name if status == "MASKED" else None)


# ---------------------------------------------------------------------------------------------
# Document / batch
# ---------------------------------------------------------------------------------------------
def _coordinate_system(doc: dict) -> dict:
    cs = dict(doc.get("coordinate_system") or DEFAULT_COORDINATE_SYSTEM)
    cs["reference_image"] = MASKED_REFERENCE_IMAGE
    return cs


def shield_document(doc: dict, include_held: bool = False, image_out_dir: str = None,
                    known_names=(), verify_ocr=None) -> dict:
    pages_in = _first(doc, ["pages", "page_results", "ocr_pages"])
    if pages_in is None:
        pages_in = [{"text": _first(doc, ["text", "ocr_text", "content"], "")}]
    doc_conf = _first(doc, ["confidence", "avg_confidence", "ocr_confidence"])

    pages = []
    for i, pg in enumerate(pages_in, 1):
        page = _read_page(pg, doc_conf, doc.get("document_status"))
        strict = page.confidence is not None and float(page.confidence) < LOW_CONF
        pages.append((_first(pg, ["page_number", "page"], i) if isinstance(pg, dict) else i, pg, page,
                      strict, detect_hits(page.text, strict)))

    # Names found anywhere in the document are masked everywhere in it.
    names = set(known_names)
    for _, _, page, _, base in pages:
        names |= collect_names(page.text, base)

    pages_out, total, ok_texts = [], 0, []
    for pno, pg, page, strict, base in pages:
        hits = merge_hits(base + propagate_names(page.text, names))
        log = [_log_entry(h) for h in hits]
        for e in log:
            e["page"] = pno

        text_blocks, masked = [], render(page.text, hits)
        if page.blocks:
            text_blocks, masked = _build_text_blocks(page, page.text, hits)
            by_id = {b["block_id"]: b["evidence_id"] for b in text_blocks}
            for e in log:
                e["block_ids"] = [bid for s, t, bid in page.spans if s < e["end"] and t > e["start"]]
                e["evidence_ids"] = [by_id[bid] for bid in e["block_ids"] if by_id.get(bid)]
        total += len(log)

        releasable = not page.held or include_held
        status = "OK" if not page.held else ("HELD_BY_READER_OVERRIDDEN" if include_held else "HELD_BY_READER")
        if not page.held:
            ok_texts.append(masked)
        if not releasable:
            masked, text_blocks = "", []

        image_status, image_name = "NOT_REQUESTED", None
        if image_out_dir is not None:
            image_status, image_name = (_mask_page_image(doc, pno, pg, page, text_blocks, image_out_dir, verify_ocr, names)
                                        if releasable else ("HELD", None))

        entry = {"page": pno, "status": status, "hold_reasons": page.hold_reasons,
                 "masked_text": masked, "ocr_confidence_min": page.confidence, "strict_mode": strict,
                 "needs_human_review": strict or image_status.startswith("NOT_RELEASED"),
                 "redaction_log": log,
                 "image_width_px": page.width_px, "image_height_px": page.height_px,
                 "text_blocks": text_blocks,
                 "image_status": image_status, "masked_image_path": image_name}
        if image_name:
            entry["masked_image_dir"] = os.path.abspath(image_out_dir)
        pages_out.append(entry)

    src = _first(doc, ["source_file", "file", "filename", "source", "image"])
    return {"schema_version": SCHEMA_VERSION,
            "coordinate_system": _coordinate_system(doc),
            "doc_id": _first(doc, ["document_id", "doc_id", "id"], os.path.basename(src) if src else "unknown"),
            "claim_document_id": doc.get("claim_document_id"),
            "source_file": os.path.basename(src) if src else None,
            "case_id": _case_id(doc),
            "doc_category": doc.get("detected_doc_category"),
            "pii_shield_version": VERSION,
            "ner": ner_layer.status(),
            "reader_status": doc.get("document_status"),
            "ready_for_extraction": any(p["masked_text"].strip() for p in pages_out if p["status"] == "OK"),
            "masked_text": "\n".join(ok_texts),
            "total_redactions": total,
            "pages": pages_out}


def shield(reader_json, include_held: bool = False, image_out_dir: str = None, verify_ocr=None):
    docs = reader_json
    if isinstance(reader_json, dict):
        docs = _first(reader_json, ["documents", "docs", "results"], [reader_json])
    out = {"pii_shield_version": VERSION, "ner": ner_layer.status(),
           "documents": [shield_document(d, include_held, image_out_dir, verify_ocr=verify_ocr) for d in docs]}
    if image_out_dir:
        out["masked_images_dir"] = os.path.abspath(image_out_dir)
    return out


def load_inputs(path):
    files = (sorted(glob.glob(os.path.join(path, "**", "*_ocr.json"), recursive=True))
             if os.path.isdir(path) else [path])
    docs = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if isinstance(d, dict) and "documents" in d and "run_id" in d:
            continue
        for x in (d if isinstance(d, list) else [d]):
            if isinstance(x, dict):
                x.setdefault("_case_hint", f)
            docs.append(x)
    return docs


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def _parse_cli(raw):
    """Returns (inputs, out_json, include_held, image_out_dir). image_out_dir: None=off, ""=default."""
    include_held = "--include-held" in raw
    image_out_dir = None
    if "--images" in raw:
        idx = raw.index("--images")
        nxt = raw[idx + 1] if idx + 1 < len(raw) else None
        if nxt and not nxt.startswith("-") and not nxt.endswith(".json"):
            image_out_dir = nxt
            raw = raw[:idx] + raw[idx + 2:]
        else:
            image_out_dir = ""
            raw = [a for a in raw if a != "--images"]
    args = [a for a in raw if not a.startswith("--")]
    if len(args) < 2:
        sys.exit("usage: python pii_shield.py <reader_json_or_dir> [<more>...] <masked_output.json>\n"
                 "       [--include-held] [--images [output_dir]] [--verify-images]")
    return args[:-1], args[-1], include_held, image_out_dir


def main(argv):
    inputs, out_json, include_held, image_out_dir = _parse_cli(argv)
    verify_ocr = tesseract_ocr_text if "--verify-images" in argv else None
    if image_out_dir == "":
        image_out_dir = os.path.splitext(os.path.abspath(out_json))[0] + "_images"
    if image_out_dir is not None:
        if not HAS_PIL:
            print("[warn] Pillow not installed - image masking disabled.  pip install Pillow", file=sys.stderr)
            image_out_dir = None
        else:
            os.makedirs(image_out_dir, exist_ok=True)

    ner = ner_layer.status()
    if not ner["available"]:
        print(f"[warn] NER layer inactive ({ner['reason']}); only rules and labels are used. "
              "pip install spacy && python -m spacy download en_core_web_sm", file=sys.stderr)

    result = shield([d for a in inputs for d in load_inputs(a)], include_held, image_out_dir, verify_ocr)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    docs = result["documents"]
    pages = [p for d in docs for p in d["pages"]]
    print(f"{len(docs)} documents | usable: {sum(d['ready_for_extraction'] for d in docs)} | "
          f"held by Reader: {sum(p['status'].startswith('HELD') for p in pages)} | "
          f"redactions: {sum(d['total_redactions'] for d in docs)} | "
          f"strict/human-review pages: {sum(p['needs_human_review'] for p in pages)} | "
          f"masked images: {sum(bool(p.get('masked_image_path')) for p in pages)}")
    if image_out_dir and any(p.get("masked_image_path") for p in pages):
        print(f"  images written to: {os.path.abspath(image_out_dir)}")


if __name__ == "__main__":
    main(sys.argv[1:])
