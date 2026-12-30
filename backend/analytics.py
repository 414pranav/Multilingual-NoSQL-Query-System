"""Compact offline rule-based fallback parser.

IMPORTANT: This module is NOT the primary query understanding engine.
The primary path is ALWAYS:
    User Question -> NLU -> ChromaDB Semantic Schema RAG -> LLM Query Planner -> Validator -> MongoDB.

These deterministic helpers run ONLY when Ollama is unreachable or fails to
produce a valid plan, so basic queries remain usable offline without returning
unsafe or unfiltered results.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from .config import settings
from .language_understanding import build_offline_english_hint, normalize_digits_and_unicode
from .query_validator import DEPARTMENT_CANONICAL
from .schema import relationships, schemas


_COLLECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "exams": (
        "exam", "exams", "examination", "marks", "mark", "score", "result", "results",
        "pass", "fail", "passed", "failed", "परीक्षा", "गुण", "अंक", "निकाल", "परिणाम",
        "उत्तीर्ण", "अनुत्तीर्ण", "नापास", "पास",
    ),
    "fees": (
        "fee", "fees", "payment", "payments", "paid", "unpaid", "pending",
        "शुल्क", "फी", "फीस", "थकबाकी", "भुगतान", "देयक",
    ),
    "attendance": (
        "attendance", "attend", "absent", "present",
        "उपस्थिती", "उपस्थिति", "हजेरी", "हाजिरी", "अनुपस्थित", "गैरहजर",
    ),
    "teachers": (
        "teacher", "teachers", "faculty", "professor", "professors", "lecturer",
        "शिक्षक", "प्राध्यापक", "अध्यापक",
    ),
    "courses": (
        "course", "courses", "subject", "subjects", "credit", "credits", "semester",
        "अभ्यासक्रम", "पाठ्यक्रम", "विषय", "क्रेडिट",
    ),
    "students": (
        "student", "students", "pupil", "learner", "cgpa", "gpa",
        "विद्यार्थी", "विद्यार्थ्य", "छात्र", "छात्रों",
    ),
}

_KNOWN_CITIES: tuple[str, ...] = (
    "Mumbai", "Pune", "Kolhapur", "Nashik", "Nagpur",
    "Satara", "Sangli", "Solapur", "Karad", "Panhala", "Thane",
)

_YEAR_PATTERNS: tuple[tuple[str, int], ...] = (
    (r"\b(?:first|1st)[\s-]+year\b|\byear\s*[-:]?\s*1\b", 1),
    (r"\b(?:second|2nd)[\s-]+year\b|\byear\s*[-:]?\s*2\b", 2),
    (r"\b(?:third|3rd)[\s-]+year\b|\byear\s*[-:]?\s*3\b", 3),
    (r"\b(?:fourth|4th|final)[\s-]+year\b|\byear\s*[-:]?\s*4\b", 4),
)

_DEFAULT_METRIC_FIELD: dict[str, Optional[str]] = {
    "students": "cgpa",
    "teachers": "experience",
    "courses": "credits",
    "attendance": None,
    "fees": "amount",
    "exams": "marks",
}


def normalize_multilingual_question(question: str) -> str:
    """Return a digit-normalized and lightly hinted text string for offline fallback."""
    return build_offline_english_hint(question)


def detect_collection(question: str) -> Optional[str]:
    """Identify the most likely collection from explicit domain terms."""
    q = normalize_multilingual_question(question).lower()
    for collection_name, keywords in _COLLECTION_KEYWORDS.items():
        for word in keywords:
            if word.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", q):
                    return collection_name
            elif word in q:
                return collection_name
    return None


def detect_query_type(question: str) -> str:
    """Classify a question as 'aggregation' or 'find' for offline fallback."""
    q = normalize_multilingual_question(question).lower()
    agg_cues = (
        "how many", "how much", "count", "number of", "average", "avg", "mean",
        "highest", "maximum", "max", "lowest", "minimum", "min", "total", "sum",
        "department wise", "department-wise", "year wise", "year-wise",
        "subject wise", "subject-wise", "percentage", "percent", "distribution",
    )
    return "aggregation" if any(cue in q for cue in agg_cues) else "find"


def detect_department(question: str) -> Optional[str]:
    """Detect a canonical department code mentioned in text."""
    q = normalize_digits_and_unicode(question).lower()
    for alias in sorted(DEPARTMENT_CANONICAL, key=len, reverse=True):
        if len(alias) <= 2:
            if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", q):
                return DEPARTMENT_CANONICAL[alias]
        elif re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", q):
            return DEPARTMENT_CANONICAL[alias]
    return None


def detect_year(question: str) -> Optional[int]:
    """Detect an integer academic year (1-4)."""
    q = normalize_multilingual_question(question).lower()
    for pattern, year in _YEAR_PATTERNS:
        if re.search(pattern, q):
            return year
    return None


def detect_city(question: str) -> Optional[str]:
    """Detect a known city name."""
    q = normalize_multilingual_question(question).lower()
    for city in _KNOWN_CITIES:
        if re.search(rf"(?<![a-z]){re.escape(city.lower())}(?![a-z])", q):
            return city
    return None


def _extract_numeric_comparison(q: str, field_pattern: str, as_int: bool = False) -> Optional[dict[str, Any]]:
    num = r"(\d+(?:\.\d+)?)"
    gt_re = r"(?:above|greater\s+than|more\s+than|over|>)"
    lt_re = r"(?:below|less\s+than|under|<)"

    for op_re, mongo_op in ((gt_re, "$gt"), (lt_re, "$lt")):
        m = re.search(rf"(?:{field_pattern})\s*{op_re}\s*{num}", q)
        if not m:
            m = re.search(rf"{num}\s*{op_re}\s*(?:{field_pattern})", q)
        if m:
            val = float(m.group(1))
            return {mongo_op: int(val) if as_int and val.is_integer() else val}
    return None


def generate_filter(question: str, collection: str) -> dict[str, Any]:
    """Build a conservative MongoDB filter dict for offline fallback."""
    q = normalize_multilingual_question(question).lower()
    query: dict[str, Any] = {}

    if collection == "students":
        dept = detect_department(q)
        if dept:
            query["department"] = dept
        year = detect_year(question)
        if year is not None:
            query["year"] = year
        city = detect_city(question)
        if city:
            query["city"] = city
        cgpa_cond = _extract_numeric_comparison(q, r"cgpa|gpa")
        if cgpa_cond:
            query["cgpa"] = cgpa_cond

    elif collection == "teachers":
        dept = detect_department(q)
        if dept:
            query["department"] = dept
        exp_cond = _extract_numeric_comparison(q, r"experience|years?", as_int=True)
        if exp_cond:
            query["experience"] = exp_cond

    elif collection == "courses":
        dept = detect_department(q)
        if dept:
            query["department"] = dept
        m = re.search(r"(\d+)\s*credits?", q)
        if m:
            query["credits"] = int(m.group(1))
        sem = re.search(r"semester\s*(\d+)", q)
        if sem:
            query["semester"] = int(sem.group(1))

    elif collection == "attendance":
        if re.search(r"\babsent\b", q):
            query["status"] = "Absent"
        elif re.search(r"\bpresent\b", q):
            query["status"] = "Present"
        m = re.search(r"\broll(?:\s*(?:no|number))?\s*#?\s*(\d+)\b", q)
        if m:
            query["roll_no"] = int(m.group(1))

    elif collection == "fees":
        if re.search(r"\b(?:pending|unpaid|due|not paid|outstanding)\b", q):
            query["payment_status"] = "Pending"
        elif re.search(r"\bpaid\b", q):
            query["payment_status"] = "Paid"
        amt_cond = _extract_numeric_comparison(q, r"amount|fees?|fee")
        if amt_cond:
            query["amount"] = amt_cond

    elif collection == "exams":
        dept = detect_department(q)
        if dept:
            query["department"] = dept
        year = detect_year(question)
        if year is not None:
            query["year"] = year
        marks_cond = _extract_numeric_comparison(q, r"marks?|score", as_int=True)
        if marks_cond:
            query["marks"] = marks_cond
        if re.search(r"\bfail(?:ed)?\b", q):
            query["result"] = "Fail"
        elif re.search(r"\bpass(?:ed)?\b", q):
            query["result"] = "Pass"

    return query


def generate_rule_fallback_plan(question: str, collection_name: str) -> dict[str, Any]:
    """Build a conservative fallback plan dict when Ollama is unavailable."""
    mongo_filter = generate_filter(question, collection_name)
    q = normalize_multilingual_question(question).lower()
    operation = "find"
    group_by: Optional[str] = None
    group_operation = "count"
    field = _DEFAULT_METRIC_FIELD.get(collection_name)

    has_top_n = bool(re.search(r"\b(?:top|first|lowest|highest|best|worst)\s+\d+\b", q))
    if collection_name == "exams" and any(term in q for term in ("distinct", "unique")):
        group_by = "course_name" if re.search(r"\bcourses?\b", q) else None
        distinct_field = "student_id" if re.search(r"\bstudents?\b", q) else None
        if group_by and distinct_field:
            operation = "group"
            group_operation = "count_distinct"
            field = distinct_field
            metric_name = f"count_distinct_{distinct_field}"
            sort = {metric_name: -1} if any(word in q for word in ("most", "highest", "top")) else {}
            number_match = re.search(
                r"\b(?:top|which|show|list|rank)\s+(\d+)\b|\b(\d+)\s+courses?\b",
                q,
            )
            if number_match:
                requested_limit = next(
                    (int(group) for group in number_match.groups() if group is not None),
                    settings.max_query_limit,
                )
                limit = min(max(requested_limit, 1), settings.max_query_limit)
            else:
                limit = settings.max_query_limit
            fallback_plan = {
                "collection": collection_name,
                "operation": operation,
                "filter": mongo_filter,
                "sort": sort,
                "projection": None,
                "group_by": group_by,
                "group_operation": group_operation,
                "field": field,
                "condition_value": None,
                "having": {},
                "lookup": None,
                "limit": limit,
                "offset": 0,
                "clarification": None,
            }
            return fallback_plan

    is_grouped = any(
        cue in q
        for cue in ("by department", "department wise", "department-wise", "each department", "by year", "year wise", "each year", "by subject", "each course")
    )

    if is_grouped:
        operation = "group"
        if "subject" in q or "course" in q:
            group_by = "subject" if collection_name == "attendance" else "course_name"
        elif "year" in q:
            group_by = "year"
        else:
            group_by = "department"
        if any(tok in q for tok in ("average", "avg", "mean")) and field:
            group_operation = "avg"
        elif any(tok in q for tok in ("total", "sum")) and field:
            group_operation = "sum"
        else:
            group_operation = "count"
            field = None
    elif any(tok in q for tok in ("how many", "count", "number of")):
        operation = "count"
        field = None
    elif any(tok in q for tok in ("average", "avg", "mean")) and field:
        operation = "avg"
    elif any(tok in q for tok in ("total", "sum", "collected")) and field:
        if collection_name == "fees" and "collected" in q and "payment_status" not in mongo_filter:
            mongo_filter["payment_status"] = "Paid"
        operation = "sum"
    elif any(tok in q for tok in ("highest", "maximum", "max", "most")) and not has_top_n and field:
        # "Show highest CGPA students" -> sorted find; "What is the highest CGPA?" -> scalar max.
        if re.search(r"\b(?:show|list|display|find|get)\b", q) and re.search(r"\b(?:students?|teachers?|courses?|exams?|records?)\b", q):
            operation = "find"
        else:
            operation = "max"
    elif any(tok in q for tok in ("lowest", "minimum", "min", "least")) and not has_top_n and field:
        if re.search(r"\b(?:show|list|display|find|get)\b", q) and re.search(r"\b(?:students?|teachers?|courses?|exams?|records?)\b", q):
            operation = "find"
        else:
            operation = "min"
    else:
        field = None

    sort: dict[str, int] = {}
    if operation == "find" and _DEFAULT_METRIC_FIELD.get(collection_name):
        metric = _DEFAULT_METRIC_FIELD[collection_name]
        if re.search(r"\b(?:top|highest|maximum|best|most)\b", q):
            sort = {metric: -1}
        elif re.search(r"\b(?:lowest|minimum|worst|least)\b", q):
            sort = {metric: 1}

    limit_match = re.search(r"\b(?:top|first|limit)\s*(\d+)\b", q)
    limit = int(limit_match.group(1)) if limit_match else settings.max_query_limit
    limit = min(max(limit, 1), settings.max_query_limit)

    fallback_plan = {
        "collection": collection_name,
        "operation": operation,
        "filter": mongo_filter,
        "sort": sort,
        "projection": None,
        "group_by": group_by,
        "group_operation": group_operation,
        "field": field,
        "condition_value": None,
        "having": {},
        "lookup": None,
        "limit": limit,
        "offset": 0,
        "clarification": None,
    }
    return add_fallback_lookup(fallback_plan, question)


def add_fallback_lookup(plan: dict[str, Any], question: str) -> dict[str, Any]:
    """Add a verified relationship lookup when fallback wording names joined fields."""
    collection_name = plan.get("collection")
    if plan.get("operation") != "find" or collection_name not in schemas:
        return plan

    q = normalize_multilingual_question(question).lower()
    words = _COLLECTION_KEYWORDS
    for relation in relationships:
        source = relation["from"]
        target = relation["to"]
        if collection_name == source["collection"]:
            related_collection = target["collection"]
            local_field = source["field"]
            foreign_field = target["field"]
        elif collection_name == target["collection"]:
            related_collection = source["collection"]
            local_field = target["field"]
            foreign_field = source["field"]
        else:
            continue

        mentioned_entity = any(
            re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", q)
            for keyword in words[related_collection]
            if keyword.isascii()
        ) or any(keyword in q for keyword in words[related_collection] if not keyword.isascii())
        if not mentioned_entity:
            continue

        related_fields = schemas[related_collection].get("fields", {})
        requested_fields = [
            field
            for field in related_fields
            if re.search(
                rf"(?<![a-z0-9]){re.escape(field.replace('_', ' '))}(?![a-z0-9])",
                q,
            )
            or re.search(rf"(?<![a-z0-9]){re.escape(field)}(?![a-z0-9])", q)
        ]
        if requested_fields:
            plan["lookup"] = {
                "collection": related_collection,
                "local_field": local_field,
                "foreign_field": foreign_field,
                "as_field": related_collection[:-1] if related_collection.endswith("s") else related_collection,
                "fields": requested_fields,
            }
            return plan
    return plan


def question_has_unresolved_constraint(question: str) -> bool:
    """Return True if a question appears to contain filter constraints."""
    normalized = normalize_multilingual_question(question).lower()
    if detect_department(question) or detect_year(question) is not None or detect_city(question):
        return True
    cues = (
        "above", "below", "greater than", "less than", "more than", "at least",
        "at most", "over ", "under ", "between ", ">", "<", "=", "named ",
        "called ", "whose name", "name is", "paid", "pending", "unpaid",
        "present", "absent", "passed", "failed", "cgpa", "gpa", "marks", "score",
        "credits", "experience", "not paid",
    )
    return any(cue in normalized for cue in cues)


def question_has_unparsed_filter_clause(question: str) -> bool:
    """Return True if fallback left a qualifying relative clause unparsed."""
    normalized = normalize_multilingual_question(question).lower()
    if re.search(r"\bpage\s+\d+\b|\boffset\s+\d+\b", normalized):
        return False
    padded = f" {normalized} "
    return any(cue in padded for cue in (" who ", " whose ", " with ", " having ", " where ", " that "))


def fallback_request_is_explicitly_unfiltered(question: str) -> bool:
    """Allow fallback unfiltered `find` only for clearly general listing requests."""
    normalized = normalize_multilingual_question(question).lower()
    tokens = re.findall(r"[a-z0-9]+|[\u0900-\u097f]+", normalized)
    allowed = {
        "show", "display", "list", "get", "retrieve", "all", "every", "the",
        "me", "please", "records", "record", "details", "detail", "information",
        "data", "of", "about", "students", "student", "pupils", "learners",
        "teachers", "teacher", "faculty", "professors", "professor", "courses",
        "course", "subjects", "subject", "attendance", "fees", "fee", "payments",
        "payment", "exams", "exam", "सर्व", "सभी", "सब", "दाखवा", "दिखाओ",
        "दिखाइए", "जानकारी", "माहिती", "तपशील", "का", "की", "के",
    }
    return bool(tokens) and all(tok in allowed for tok in tokens)
