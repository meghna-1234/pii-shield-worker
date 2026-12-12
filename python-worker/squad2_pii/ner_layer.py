

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator, List, Optional, Tuple

DEFAULT_MODEL = "en_core_web_sm"

PERSON_LABELS = frozenset({"PERSON"})
LOCATION_LABELS = frozenset({"GPE", "LOC"})   # FAC is too noisy on clinical phrases

# Words that NER models routinely mistake for people or places in clinical text.
_BUILTIN_ALLOWLIST = frozenset({
    "parkinson", "alzheimer", "crohn", "graves", "hashimoto", "hodgkin", "bell", "down", "wilson", "cushing",
    "addison", "marfan", "raynaud", "meniere", "huntington", "tourette", "asperger", "kawasaki", "foley",
    "summary", "report", "reports", "discharge", "certificate", "consent", "declaration", "record", "records",
    "assessment", "neurological", "physiotherapy", "radiology", "laboratory", "pathology", "biometry",
    "anaesthesia", "anesthesia", "operative", "notes", "note", "prescription", "medications", "instructions",
    "invoice", "bill", "claim", "form", "sheet", "chart", "history", "examination", "investigation",
    "hospital", "hospitals", "private", "limited", "clinic", "centre", "center", "medical", "institute",
    "anaesth", "anesth", "ophth", "orthop", "gen", "surg", "obg", "ent", "dnb", "dgo", "mch", "frcs", "mbbs",
    "anaesthetist", "anesthetist", "surgeon", "consultant", "physician", "radiologist", "pathologist",
    "ophthalmologist", "orthopaedic", "orthopedic", "cardiologist", "neurologist", "physiotherapist",
    "iol", "lasik", "homide", "omega", "tab", "cap", "inj", "tds", "bd", "mri", "ct", "ecg", "eeg",
    "left", "right", "upper", "lower", "lumbar", "cervical", "thoracic",
})

# Gazetteer: Indian states / UTs and major cities. The small NER model misses many of these in
# short OCR lines; a list is cheap and exact. Extend via PII_GAZETTEER_EXTRA (comma separated).
_PLACES = """
andhra pradesh,arunachal pradesh,assam,bihar,chhattisgarh,goa,gujarat,haryana,himachal pradesh,jharkhand,
karnataka,kerala,madhya pradesh,maharashtra,manipur,meghalaya,mizoram,nagaland,odisha,orissa,punjab,
rajasthan,sikkim,tamil nadu,telangana,tripura,uttar pradesh,uttarakhand,west bengal,delhi,new delhi,
jammu,kashmir,ladakh,chandigarh,puducherry,pondicherry,mumbai,pune,nagpur,nashik,thane,aurangabad,solapur,
kolhapur,ahmedabad,surat,vadodara,rajkot,bhavnagar,jamnagar,gandhinagar,jaipur,jodhpur,udaipur,kota,
ajmer,bikaner,lucknow,kanpur,agra,varanasi,allahabad,prayagraj,meerut,ghaziabad,noida,gorakhpur,bareilly,
aligarh,moradabad,bhopal,indore,gwalior,jabalpur,ujjain,sagar,dewas,satna,rewa,ratlam,raipur,bilaspur,
bhilai,durg,patna,gaya,muzaffarpur,bhagalpur,ranchi,jamshedpur,dhanbad,bokaro,kolkata,howrah,durgapur,
siliguri,asansol,bhubaneswar,cuttack,puri,rourkela,guwahati,dibrugarh,silchar,shillong,imphal,agartala,
amritsar,ludhiana,jalandhar,patiala,mohali,dehradun,haridwar,roorkee,shimla,srinagar,gurgaon,gurugram,
faridabad,panipat,rohtak,hisar,ambala,chennai,coimbatore,madurai,salem,tiruchirappalli,trichy,tirunelveli,
vellore,erode,hyderabad,secunderabad,warangal,nizamabad,karimnagar,visakhapatnam,vijayawada,guntur,tirupati,
nellore,kurnool,bengaluru,bangalore,mysuru,mysore,mangaluru,mangalore,hubli,dharwad,belgaum,belagavi,
kochi,cochin,thiruvananthapuram,trivandrum,kozhikode,calicut,thrissur,kollam,kannur,panaji,margao
"""
_GAZETTEER = frozenset(p.strip() for p in _PLACES.replace("\n", "").split(",") if p.strip())


def _gazetteer_regex():
    extra = {w.strip().lower() for w in os.getenv("PII_GAZETTEER_EXTRA", "").split(",") if w.strip()}
    names = sorted(_GAZETTEER | extra, key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in names)
                      + r")(?![A-Za-z])", re.IGNORECASE)


def _gazetteer_hits(text: str) -> List["Entity"]:
    rx = _gazetteer_regex()
    return [Entity(m.start(), m.end(), "ADDRESS", "gazetteer_location") for m in rx.finditer(text)
            if "\n" not in m.group()]


# Lines that state clinical content: a statistical "person" here is almost always a procedure or drug
# phrase mangled by OCR noise, never the patient. Identity fields are handled by the label rules.
_CLINICAL_LINE = re.compile(
    r"(?i)^\W*(?:diagnosis|procedure|operation|impression|findings?|investigations?|treatment|advice|"
    r"medications?|complaints?|history|plan|hospital\s+course|discharge\s+condition)\b")

_DOCTOR_PREFIX = re.compile(r"(?i)\b(?:dr|doctor|prof|professor)\.?\s*$")
_MIN_ENTITY_LEN = 3


@dataclass(frozen=True)
class Entity:
    start: int          # offsets into the original text
    end: int
    kind: str           # "NAME" or "ADDRESS"
    rule: str           # "ner_person" or "ner_location"


def _allowlist() -> frozenset:
    extra = {w.strip().lower() for w in os.getenv("PII_NER_ALLOWLIST", "").split(",") if w.strip()}
    return _BUILTIN_ALLOWLIST | extra


@lru_cache(maxsize=4)
def _load(model_name: str):
    """Load a spaCy pipeline once. Returns None when spaCy or the model is unavailable."""
    try:
        import spacy
        return spacy.load(model_name, exclude=["lemmatizer"])
    except (ImportError, OSError):
        return None


def _model_name() -> str:
    return os.getenv("PII_NER_MODEL", DEFAULT_MODEL)


def status() -> dict:
    """Report whether the NER layer is active, for audit output and startup logs."""
    if os.getenv("PII_NER_DISABLE") == "1":
        return {"available": False, "model": None, "reason": "disabled"}
    name = _model_name()
    if _load(name) is None:
        return {"available": False, "model": name, "reason": "spaCy or model not installed"}
    return {"available": True, "model": name, "reason": None}


def _lines(text: str) -> Iterator[Tuple[int, str]]:
    pos = 0
    for line in text.split("\n"):
        yield pos, line
        pos += len(line) + 1


# Everyday and clinical words that stay lower-case in the "sentence-like" variant of an ALL-CAPS line,
# so the model sees proper nouns as the only capitalised words.
_COMMON_WORDS = frozenset({
    "a", "an", "the", "of", "for", "to", "in", "on", "at", "by", "with", "and", "or", "from", "is", "was",
    "are", "were", "be", "been", "has", "had", "have", "after", "before", "during", "under", "advised",
    "admitted", "admission", "discharged", "discharge", "referred", "seen", "treated", "operated",
    "underwent", "reported", "presented", "brought", "accompanied", "informed", "patient", "male",
    "female", "age", "sex", "date", "ward", "bed", "hospital", "clinic", "diagnosis", "procedure",
    "surgery", "cataract", "fracture", "fever", "pain", "disc", "herniation", "left", "right", "eye",
    "knee", "hip", "spine", "report", "summary", "history", "complaints", "complaint", "follow", "up",
    "review", "advice", "medication", "medications", "tablet", "tablets", "injection", "daily", "twice",
    "her", "his", "their", "him", "she", "he", "they", "son", "daughter", "wife", "husband", "mother",
    "father", "brother", "sister", "relative", "attendant", "by", "who", "which", "this", "that",
    "stable", "normal", "mild", "moderate", "severe", "acute", "chronic",
})


def _sentence_like(line: str) -> str:
    return re.sub(r"[A-Za-z]+", lambda m: m.group().lower() if m.group().lower() in _COMMON_WORDS
                  else m.group().capitalize(), line)


def _variants(line: str) -> List[str]:
    """The line itself, plus same-length re-cased copies when the line is ALL CAPS (offsets stay valid)."""
    out = [line]
    if len(line) > _MIN_ENTITY_LEN and line.isupper():
        out += [v for v in (_sentence_like(line), line.title()) if len(v) == len(line)]
    return out


def _trim_common_edges(line: str, start: int, end: int) -> Tuple[int, int]:
    """Drop field words the model glued onto an entity ('Ravi Kumar  Age' -> 'Ravi Kumar')."""
    while True:
        first = _WORD.match(line, start)
        last = re.search(r"([A-Za-z]+)\W*$", line[start:end])
        if first and first.group().lower() in _COMMON_WORDS and end > first.end():
            start = first.end()
            while start < end and not line[start].isalpha():
                start += 1
        elif last and last.group(1).lower() in _COMMON_WORDS and start < end - len(last.group(1)):
            end = start + last.start(1)
            while end > start and not line[end - 1].isalpha():
                end -= 1
        else:
            return start, end


def _acceptable(line: str, start: int, end: int, allow: frozenset) -> bool:
    surface = line[start:end]
    if len(surface.strip()) < _MIN_ENTITY_LEN or not any(c.isalpha() for c in surface):
        return False
    if any(c.isdigit() for c in surface):
        return False
    words = re.findall(r"[A-Za-z]+", surface.lower())
    if not words or all(w in allow for w in words):
        return False
    return True


_TITLES = frozenset({"dr", "mr", "mrs", "ms", "smt", "shri", "master", "baby", "prof", "doctor"})
_WORD = re.compile(r"[A-Za-z]+")


def _is_name_like(word: str, allow: frozenset) -> bool:
    low = word.lower()
    return (len(word) >= _MIN_ENTITY_LEN and (word.isupper() or word.istitle())
            and low not in _COMMON_WORDS and low not in allow and low not in _TITLES)


def _extend_name(line: str, start: int, end: int, allow: frozenset, max_words: int = 2) -> Tuple[int, int]:
    """Fail closed on names: a person found by the model also covers directly adjacent capitalised words
    (models often tag only the surname, e.g. 'RAMESH [VERMA]'), unless they are common/clinical words."""
    for _ in range(max_words):
        m = re.search(r"([A-Za-z]+)[ \t]+$", line[:start])
        if not m or not _is_name_like(m.group(1), allow):
            break
        start = m.start(1)
    for _ in range(max_words):
        m = re.match(r"[ \t]+([A-Za-z]+)", line[end:])
        if not m or not _is_name_like(m.group(1), allow):
            break
        end += m.end()
    return start, end


def detect_entities(text: str) -> List[Entity]:
    """Return PERSON (-> NAME) and location (-> ADDRESS) entities found in ``text``."""
    if not text or os.getenv("PII_NER_DISABLE") == "1":
        return []
    nlp = _load(_model_name())
    if nlp is None:
        return _gazetteer_hits(text)

    allow = _allowlist()
    jobs = [(offset, candidate) for offset, line in _lines(text) if line.strip()
            for candidate in _variants(line)]
    found: List[Entity] = []
    docs = nlp.pipe((candidate for _, candidate in jobs), batch_size=64)
    for (offset, candidate), doc in zip(jobs, docs):
        for ent in doc.ents:
            if ent.label_ in PERSON_LABELS:
                kind, rule = "NAME", "ner_person"
            elif ent.label_ in LOCATION_LABELS:
                kind, rule = "ADDRESS", "ner_location"
            else:
                continue
            start, end = ent.start_char, ent.end_char
            while start < end and candidate[start].isspace():
                start += 1
            while end > start and candidate[end - 1].isspace():
                end -= 1
            if not _acceptable(candidate, start, end, allow):
                continue
            if kind == "NAME":
                start, end = _trim_common_edges(candidate, start, end)
                if _DOCTOR_PREFIX.search(candidate[:start]) or _CLINICAL_LINE.match(candidate):
                    continue
                start, end = _extend_name(candidate, start, end, allow)
            found.append(Entity(offset + start, offset + end, kind, rule))
    return _dedupe(found + _gazetteer_hits(text))


def _dedupe(entities: List[Entity]) -> List[Entity]:
    seen, out = set(), []
    for e in entities:
        key = (e.start, e.end, e.kind)
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out
