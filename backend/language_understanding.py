"""Natural language & script understanding for multilingual queries.

Supports English, Marathi, Hindi, Hinglish, Marathi-English, and Hindi-English.
For non-English / mixed queries, uses Ollama to extract a concise English
semantic hint for ChromaDB schema retrieval. Lightweight deterministic helpers
are retained strictly for Devanagari digit normalization, language tagging, and
offline fallback when Ollama is unavailable.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

import requests

from .config import settings


logger = logging.getLogger("multilingual_nosql.nlu")

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_WORD_RE = re.compile(r"[a-zA-Z]+")
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Distinctive Marathi markers (Devanagari) used to distinguish Marathi vs Hindi
# when script alone is shared (both use Devanagari).
_MARATHI_MARKERS = (
    "आहे", "आहेत", "नाही", "मला", "सर्व", "दाखवा", "दाखव", "सांगा", "काढा", "मोजा",
    "विद्यार्थ्यांची", "विद्यार्थ्यांचे", "विद्यार्थ्यांना", "विद्यार्थी", "शिक्षकांची",
    "मधील", "मधले", "मधल्या", "मधून", "येथील", "पेक्षा", "जास्त", "कमी", "सरासरी",
    "एकूण", "किती", "कोणत्या", "कोणता", "कोणती", "प्रत्येक", "विभागाचे", "विभागातील",
    "असलेले", "असलेल्या", "असलेला", "हजेरी", "उपस्थिती", "थकबाकी", "भरलेली", "गुण",
    "नापास", "उत्तीर्ण", "अभ्यासक्रम", "वर्षातील", "वर्षाचे",
)

_HINDI_MARKERS = (
    "है", "हैं", "नहीं", "मुझे", "सभी", "दिखाओ", "दिखाइए", "बताओ", "बताइए", "निकालो",
    "छात्र", "छात्रों", "विद्यार्थियों", "शिक्षकों", "कितने", "कितनी", "कितना",
    "से", "में", "का", "की", "के", "ज्यादा", "अधिक", "कम", "औसत", "कुल",
    "कौन", "प्रत्येक", "हर", "विभाग", "अंक", "परीक्षाओं", "फीस", "शुल्क",
    "उपस्थिति", "हाजिरी", "भुगतान", "नतीजे", "परिणाम",
)

# Romanized Marathi/Hindi tokens for Hinglish and mixed-language detection.
_ROMAN_MARATHI_TOKENS = frozenset({
    "mala", "dakhva", "dakhava", "sanga", "ahe", "ahet", "nahi", "kiti",
    "vidyarthi", "vidyarthyanchi", "sarv", "sarva", "madhil", "madhe", "peksha",
    "jast", "kami", "ekun", "sarasari", "konta", "konti", "konte", "bharli",
    "hajari", "upasthiti", "shulk", "gun", "shikshak",
})

_ROMAN_HINDI_TOKENS = frozenset({
    "mujhe", "dikhao", "dikha", "batao", "bata", "kitne", "kitni", "kitna",
    "hai", "hain", "nahi", "sabhi", "chhatra", "chhatron", "ka", "ki", "ke",
    "se", "mein", "zyada", "jyada", "kam", "kul", "ausat", "kaun",
    "jin", "jinka", "jinki", "jinke", "wale", "wali", "paisa", "paise",
    "ank", "bhari", "baaki", "baki",
})


@dataclass(frozen=True)
class LanguageAnalysis:
    original_question: str
    detected_language: str  # "en", "mr", "hi", "hinglish", "mr-en", "hi-en"
    has_devanagari: bool
    normalized_digits_text: str
    semantic_search_query: str
    nlu_source: str  # "heuristic", "ollama", "offline_fallback"


def normalize_digits_and_unicode(text: str) -> str:
    """Normalize Unicode to NFC and convert Devanagari digits to ASCII digits."""
    normalized = unicodedata.normalize("NFC", str(text or "").strip())
    return normalized.translate(DEVANAGARI_DIGITS)


def detect_language(text: str) -> str:
    """Identify the likely language/mix of a user question."""
    clean = normalize_digits_and_unicode(text)
    lower = clean.lower()
    has_devanagari = bool(DEVANAGARI_RE.search(clean))
    latin_tokens = [tok.lower() for tok in LATIN_WORD_RE.findall(clean)]
    # Ignore short 1-2 char acronyms/departments when counting English prose words.
    english_like_tokens = [
        tok for tok in latin_tokens
        if tok not in _ROMAN_MARATHI_TOKENS and tok not in _ROMAN_HINDI_TOKENS
    ]
    has_substantial_latin = len(english_like_tokens) >= 2

    if has_devanagari:
        mr_score = sum(1 for m in _MARATHI_MARKERS if m in clean)
        hi_score = sum(1 for m in _HINDI_MARKERS if m in clean)
        if mr_score > hi_score:
            return "mr-en" if has_substantial_latin else "mr"
        if hi_score > mr_score:
            return "hi-en" if has_substantial_latin else "hi"
        # Tie-breaker: common Marathi postposition / ending.
        if "ची" in clean or "चे" in clean or "च्या" in clean or "वा" in clean:
            return "mr-en" if has_substantial_latin else "mr"
        return "hi-en" if has_substantial_latin else "hi"

    token_set = set(tok.lower() for tok in latin_tokens)
    mr_roman = len(token_set & _ROMAN_MARATHI_TOKENS)
    hi_roman = len(token_set & _ROMAN_HINDI_TOKENS)
    if mr_roman > 0 and mr_roman > hi_roman:
        return "mr-en"
    if hi_roman > 0:
        return "hinglish" if english_like_tokens else "hi-en"
    return "en"


# Minimal vocabulary helper strictly for offline fallback / ChromaDB retrieval hint
# when Ollama is unavailable. Not used to restrict natural language understanding.
_OFFLINE_TERM_MAP: dict[str, str] = {
    "विद्यार्थ्यांची": "students", "विद्यार्थ्यांचे": "students", "विद्यार्थ्यांना": "students",
    "विद्यार्थियों": "students", "विद्यार्थी": "students", "छात्रों": "students", "छात्र": "students",
    "शिक्षकांची": "teachers", "शिक्षकों": "teachers", "शिक्षक": "teachers",
    "प्राध्यापक": "teachers", "अध्यापक": "teachers",
    "अभ्यासक्रम": "courses", "पाठ्यक्रम": "courses", "विषय": "courses", "क्रेडिट": "credits",
    "उपस्थिती": "attendance", "उपस्थिति": "attendance", "हजेरी": "attendance", "हाजिरी": "attendance",
    "अनुपस्थित": "absent", "गैरहजर": "absent", "उपस्थित": "present",
    "थकबाकी": "pending fees", "बाकी": "pending fees", "भरलेली": "paid fees",
    "शुल्क": "fees", "फीस": "fees", "फी": "fees", "भुगतान": "payment",
    "परीक्षाओं": "exams", "परीक्षाएं": "exams", "परीक्षांची": "exams", "परीक्षेतील": "exams",
    "परीक्षा": "exam", "अंक": "marks", "गुण": "marks", "मार्क्स": "marks",
    "निकाल": "result", "परिणाम": "result", "नतीजे": "result",
    "उत्तीर्ण": "pass", "अनुत्तीर्ण": "fail", "नापास": "fail", "पास": "pass",
    "सरासरी": "average", "औसत": "average", "एकूण": "total", "कुल": "total",
    "सर्वाधिक": "highest", "अधिकतम": "maximum", "किमान": "minimum", "न्यूनतम": "lowest",
    "पेक्षा जास्त": "greater than", "पेक्षा कमी": "less than",
    "किती": "how many count", "कितने": "how many count", "कितनी": "how many count",
    "कितना": "how much total", "संख्या": "count",
    "विभागनिहाय": "department wise", "विभाग": "department",
    "मुंबई": "Mumbai", "पुणे": "Pune", "कोल्हापूर": "Kolhapur", "कोल्हापुर": "Kolhapur",
    "नाशिक": "Nashik", "नागपूर": "Nagpur", "नागपुर": "Nagpur",
    "सांगली": "Sangli", "सातारा": "Satara", "सोलापूर": "Solapur", "सोलापुर": "Solapur",
    "कराड": "Karad", "पन्हाळा": "Panhala", "ठाणे": "Thane",
    "पहिल्या वर्ष": "year 1", "प्रथम वर्ष": "year 1", "पहले वर्ष": "year 1",
    "दुसऱ्या वर्ष": "year 2", "द्वितीय वर्ष": "year 2", "दूसरे वर्ष": "year 2",
    "तिसऱ्या वर्ष": "year 3", "तृतीय वर्ष": "year 3", "तीसरे वर्ष": "year 3",
    "चौथ्या वर्ष": "year 4", "चतुर्थ वर्ष": "year 4", "चौथे वर्ष": "year 4",
    "दाखवा": "show", "दिखाओ": "show", "दिखाइए": "show", "सांगा": "show", "बताओ": "show",
}


def build_offline_english_hint(text: str) -> str:
    """Convert Devanagari digits and common terms to English hints for fallback/RAG."""
    q = normalize_digits_and_unicode(text).lower()
    for term in sorted(_OFFLINE_TERM_MAP, key=len, reverse=True):
        if term in q:
            q = q.replace(term, f" {_OFFLINE_TERM_MAP[term]} ")
    return " ".join(q.split())


def llm_semantic_hint(question: str, timeout_seconds: Optional[int] = None) -> Optional[str]:
    """Use Ollama to produce a concise English semantic summary for RAG retrieval.

    Only called when the question contains non-English script or romanized Indic
    words so English queries pay zero extra latency.
    """
    prompt = (
        "Translate the following college database question into fluent, complete English for semantic search. "
        "Translate every Hindi/Marathi/Hinglish word including pronouns and verbs (e.g., jinki/jinka->whose, "
        "hai/ahe->is/are, dakhva/dikhao->show, madhil->from/in, peksha jast->above, kami->below, kitne/kiti->how many). "
        "Preserve numbers, city names, department codes, and metrics. "
        "Do NOT answer the question. Return ONLY JSON: "
        '{"english_query": "...", "language": "en|mr|hi|hinglish|mr-en|hi-en"}.\n'
        f"Question: {json.dumps(question, ensure_ascii=False)}\nJSON:"
    )
    try:
        response = requests.post(
            settings.ollama_url,
            headers=(
                {"Authorization": f"Bearer {settings.ollama_api_key}"}
                if settings.ollama_api_key
                else {}
                ),
            json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0, "num_ctx": settings.ollama_num_ctx},
            },
            timeout=timeout_seconds or min(settings.ollama_timeout_seconds, 45),
        )
        response.raise_for_status()
        raw = response.json().get("response", "")
        if not isinstance(raw, str) or not raw.strip():
            return None
        parsed = json.loads(raw)
        english = str(parsed.get("english_query", "")).strip()
        if english and not DEVANAGARI_RE.search(english):
            return english[:300]
    except Exception as exc:
        logger.debug("LLM semantic hint skipped: %s", type(exc).__name__)
    return None


def analyze_question(question: str, use_llm_hint: bool = True) -> LanguageAnalysis:
    """Analyze question language and produce an English semantic query for RAG."""
    original = unicodedata.normalize("NFC", str(question or "").strip())
    normalized = normalize_digits_and_unicode(original)
    lang = detect_language(original)
    has_dev = bool(DEVANAGARI_RE.search(original))

    if lang == "en" and not has_dev:
        return LanguageAnalysis(
            original_question=original,
            detected_language="en",
            has_devanagari=False,
            normalized_digits_text=normalized,
            semantic_search_query=normalized,
            nlu_source="heuristic",
        )

    if use_llm_hint:
        hint = llm_semantic_hint(normalized)
        if hint:
            return LanguageAnalysis(
                original_question=original,
                detected_language=lang,
                has_devanagari=has_dev,
                normalized_digits_text=normalized,
                semantic_search_query=hint,
                nlu_source="ollama",
            )

    offline_hint = build_offline_english_hint(normalized)
    return LanguageAnalysis(
        original_question=original,
        detected_language=lang,
        has_devanagari=has_dev,
        normalized_digits_text=normalized,
        semantic_search_query=offline_hint or normalized,
        nlu_source="offline_fallback",
    )
