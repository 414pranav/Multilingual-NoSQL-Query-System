"""Strict query validation, security checks, and value canonicalization.

Ensures every LLM-generated or fallback query plan is strictly read-only,
uses only allowlisted collections, fields, operators, and verified relationships,
respects complexity/depth/limit bounds, and never permits code execution or
arbitrary MongoDB pipeline injection.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import settings
from .schema import (
    ALLOWED_COLLECTIONS,
    INTERNAL_FIELDS,
    is_verified_relationship,
    schemas,
)


CollectionName = Literal["students", "teachers", "courses", "attendance", "fees", "exams"]
Operation = Literal["find", "count", "sum", "avg", "min", "max", "group", "distinct"]
GroupOperation = Literal["count", "count_distinct", "sum", "avg", "min", "max", "percentage_where"]

ALLOWED_OPERATORS: frozenset[str] = frozenset({
    "$eq", "$ne", "$gt", "$gte", "$lt", "$lte",
    "$in", "$nin", "$regex", "$options", "$exists",
})
LOGICAL_OPERATORS: frozenset[str] = frozenset({"$and", "$or"})
ALLOWED_PIPELINE_STAGES: frozenset[str] = frozenset({
    "$match", "$group", "$sort", "$skip", "$limit",
    "$project", "$count", "$lookup", "$unwind", "$addFields",
})
FORBIDDEN_OPERATOR_SUBSTRINGS: frozenset[str] = frozenset({
    "$where", "$function", "$accumulator", "$out", "$merge",
    "$js", "$mapReduce", "$eval", "$exec", "$graphLookup",
    "$facet", "$unionWith", "$setWindowFields",
})

NUMERIC_FIELDS: dict[str, set[str]] = {
    name: set(definition.get("numeric_fields", []))
    for name, definition in schemas.items()
}

DEPARTMENT_CANONICAL: dict[str, str] = {
    "cse": "CSE",
    "cs": "CSE",
    "computer science": "CSE",
    "computer science and engineering": "CSE",
    "computer engineering": "CSE",
    "it": "IT",
    "information technology": "IT",
    "aiml": "AIML",
    "ai/ml": "AIML",
    "ai and ml": "AIML",
    "artificial intelligence": "AIML",
    "artificial intelligence and machine learning": "AIML",
    "entc": "ENTC",
    "e&tc": "ENTC",
    "electronics and telecommunication": "ENTC",
    "electronics and telecommunications": "ENTC",
    "ece": "ECE",
    "electronics and communication": "ECE",
    "electronics": "ECE",
    "mechanical": "Mechanical",
    "mech": "Mechanical",
    "mechanical engineering": "Mechanical",
    "civil": "Civil",
    "civil engineering": "Civil",
}

_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")

_PROMPT_INJECTION_PATTERNS = (
    r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions",
    r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|rules)",
    r"(?:reveal|show|print|dump|leak|output)\s+(?:the\s+|your\s+)?(?:system\s+prompt|secrets?|api\s+keys?|passwords?|env(?:ironment)?(?:\s+variables?)?)",
    r"(?:run|execute|eval)\s+(?:shell|bash|powershell|python|javascript|arbitrary|system)\s*(?:code|commands?)?",
    r"\b(?:drop|truncate|delete|remove|wipe|destroy|update|modify|insert|replace)\s+(?:the\s+|all\s+)?(?:database|collection|table|records?|documents?|students?|teachers?|courses?|attendance|fees?|exams?)\b",
    r"\b(?:db\.|collection\.)|(?:\$where|\$function|\$accumulator|\$out|\$merge)\b",
)


class QueryPlanError(ValueError):
    """Raised when a query plan or pipeline violates security/schema rules."""


class LookupSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    collection: CollectionName
    local_field: str
    foreign_field: str
    as_field: str = "joined"
    fields: Optional[list[str]] = None


class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    collection: Optional[CollectionName] = None
    operation: Operation
    filter: dict[str, Any] = Field(default_factory=dict)
    sort: dict[str, int] = Field(default_factory=dict)
    projection: Optional[list[str]] = None
    group_by: Optional[str] = None
    field: Optional[str] = None
    group_operation: GroupOperation = "count"
    condition_value: Optional[Any] = None
    having: dict[str, Any] = Field(default_factory=dict)
    lookup: Optional[LookupSpec] = None
    limit: int = Field(default=100, ge=1)
    offset: int = Field(default=0, ge=0)
    response_language: Optional[str] = None
    explanation: Optional[str] = None
    clarification: Optional[str] = None


def check_prompt_injection(question: str) -> Optional[str]:
    """Return a safe refusal reason if the question attempts injection or writes."""
    if not isinstance(question, str):
        return "Question must be text."
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, question, flags=re.IGNORECASE):
            return "I can only answer read-only questions about the college database."
    return None


def _schema_for(collection: str, schema_context: Any = None) -> Optional[dict[str, Any]]:
    if isinstance(schema_context, dict):
        candidate = schema_context.get(collection)
        if isinstance(candidate, dict):
            return candidate
    elif isinstance(schema_context, list):
        for candidate in schema_context:
            if isinstance(candidate, dict) and candidate.get("collection") == collection:
                return candidate
    return schemas.get(collection)


def _field_map(schema: dict[str, Any]) -> dict[str, Any]:
    fields = schema.get("fields", {})
    if isinstance(fields, dict):
        return {k: v for k, v in fields.items() if k not in INTERNAL_FIELDS}
    if isinstance(fields, list):
        return {f: {} for f in fields if f not in INTERNAL_FIELDS}
    return {}


def _numeric_fields(collection: str, schema_context: Any = None) -> set[str]:
    schema = _schema_for(collection, schema_context)
    if schema and isinstance(schema.get("numeric_fields"), list):
        return set(schema["numeric_fields"])
    return NUMERIC_FIELDS.get(collection, set())


def _is_safe_scalar(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, str) and value.startswith("$"):
        return False
    return value is None or type(value) in (str, int, bool)


def _value_matches_field_type(field: str, value: Any, schema: dict[str, Any]) -> bool:
    field_info = _field_map(schema).get(field)
    if not isinstance(field_info, dict):
        return True
    field_type = field_info.get("type")
    if value is None or field_type in (None, "mixed"):
        return True
    if field_type == "number":
        return type(value) in (int, float) and math.isfinite(float(value))
    if field_type == "string":
        return isinstance(value, str)
    if field_type == "boolean":
        return type(value) is bool
    if field_type == "date":
        return isinstance(value, str)
    return False


def _validate_regex(pattern: Any, options: Any) -> bool:
    if not isinstance(pattern, str) or len(pattern) > 150:
        return False
    # Reject backtracking-prone or advanced regex constructs.
    if re.search(r"[+*{]|\\[1-9]|\(\?", pattern):
        return False
    if options not in ("", "i"):
        return False
    try:
        re.compile(pattern)
    except re.error:
        return False
    return True


def explain_filter_error(collection: str, query_filter: Any, schema_context: Any = None) -> Optional[str]:
    """Return None if `query_filter` is valid, otherwise an actionable error string."""
    if collection not in ALLOWED_COLLECTIONS:
        return f"Collection '{collection}' is not allowed."
    schema = _schema_for(collection, schema_context)
    if schema is None:
        return f"No schema found for collection '{collection}'."
    if not isinstance(query_filter, dict):
        return "Filter must be a JSON object."
    allowed_fields = set(_field_map(schema))
    numeric_fields = _numeric_fields(collection, schema_context)
    nodes_seen = 0

    def check_node(node: Any, depth: int) -> Optional[str]:
        nonlocal nodes_seen
        if depth > 5:
            return "Filter nesting depth exceeds maximum (5)."
        if not isinstance(node, dict):
            return "Each filter condition must be a JSON object."
        nodes_seen += len(node)
        if nodes_seen > 40:
            return "Filter exceeds maximum complexity (40 nodes)."

        for key, value in node.items():
            if not isinstance(key, str):
                return "Filter keys must be strings."
            if key in LOGICAL_OPERATORS:
                if not isinstance(value, list) or not 1 <= len(value) <= 10:
                    return f"Logical operator '{key}' requires a list of 1 to 10 condition objects."
                for child in value:
                    err = check_node(child, depth + 1)
                    if err:
                        return err
                continue
            if key.startswith("$"):
                return f"Operator '{key}' is not allowed at filter root."
            if key not in allowed_fields or key in INTERNAL_FIELDS:
                owners = sorted(
                    coll for coll in ALLOWED_COLLECTIONS
                    if coll != collection and key in _field_map(_schema_for(coll, schema_context) or {})
                )
                owner_hint = f" That field exists in collection(s): {owners}." if owners else ""
                return (
                    f"Field '{key}' does not exist in collection '{collection}'. "
                    f"Allowed fields for '{collection}': {sorted(allowed_fields)}.{owner_hint}"
                )
            if isinstance(value, dict):
                if not value:
                    return f"Filter operator object for '{key}' cannot be empty."
                for op in value:
                    if op not in ALLOWED_OPERATORS:
                        return f"Operator '{op}' on field '{key}' is not allowed."
                if "$options" in value and "$regex" not in value:
                    return f"'$options' on field '{key}' requires '$regex'."
                if "$regex" in value:
                    if key in numeric_fields:
                        return f"'$regex' is not allowed on numeric field '{key}'."
                    if not _validate_regex(value["$regex"], value.get("$options", "i")):
                        return f"Unsafe or invalid regex on field '{key}'."
                    if not _value_matches_field_type(key, value["$regex"], schema):
                        return f"Regex value type mismatch on field '{key}'."
                for op, operand in value.items():
                    if op in {"$in", "$nin"}:
                        if not isinstance(operand, list) or not 1 <= len(operand) <= 30:
                            return f"'{op}' on '{key}' requires a list of 1 to 30 values."
                        if not all(_is_safe_scalar(item) and _value_matches_field_type(key, item, schema) for item in operand):
                            return f"Invalid value type inside '{op}' for field '{key}'."
                        if key in numeric_fields and any(
                            type(item) not in (int, float) or not math.isfinite(float(item))
                            for item in operand
                        ):
                            return f"Numeric field '{key}' requires numeric values in '{op}'."
                    elif op == "$options":
                        if not isinstance(operand, str):
                            return f"'$options' on '{key}' must be a string."
                    elif op == "$exists":
                        if type(operand) is not bool:
                            return f"'$exists' on '{key}' must be a boolean."
                    elif op == "$regex":
                        continue
                    elif key in numeric_fields:
                        if type(operand) not in (int, float) or not math.isfinite(float(operand)):
                            return f"Numeric field '{key}' requires a finite number for '{op}'."
                    elif not _is_safe_scalar(operand) or not _value_matches_field_type(key, operand, schema):
                        return f"Invalid value or type for field '{key}' with operator '{op}'."
            else:
                if not _is_safe_scalar(value) or not _value_matches_field_type(key, value, schema):
                    return f"Invalid value or type for field '{key}'."
                if key in numeric_fields and (type(value) not in (int, float) or not math.isfinite(float(value))):
                    return f"Numeric field '{key}' requires a finite number."
        return None

    return check_node(query_filter, 0)


def validate_filter(collection: str, query_filter: Any, schema_context: Any = None) -> bool:
    """Recursively validate a MongoDB filter dict against schema and safety rules."""
    return explain_filter_error(collection, query_filter, schema_context) is None


def validate_having(having: Any, allowed_keys: set[str]) -> bool:
    """Validate post-group `$match` conditions on computed metrics or group key."""
    if not isinstance(having, dict):
        return False
    if not having:
        return True
    if len(having) > 6:
        return False
    allowed_ops = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"}
    for key, value in having.items():
        if key not in allowed_keys:
            return False
        if isinstance(value, dict):
            if not value or any(op not in allowed_ops for op in value):
                return False
            for op, operand in value.items():
                if op in {"$in", "$nin"}:
                    if not isinstance(operand, list) or not 1 <= len(operand) <= 20:
                        return False
                    if not all(_is_safe_scalar(item) for item in operand):
                        return False
                elif not _is_safe_scalar(operand):
                    return False
        elif not _is_safe_scalar(value):
            return False
    return True


def _canonical_categorical_lookup(collection: str, schema_context: Any) -> dict[str, dict[str, Any]]:
    schema = _schema_for(collection, schema_context) or {}
    lookup: dict[str, dict[str, Any]] = {}
    cat_vals = schema.get("categorical_values", {})
    if isinstance(cat_vals, dict):
        for field, values in cat_vals.items():
            if isinstance(values, list):
                lookup[field] = {
                    str(v).strip().lower(): v for v in values if isinstance(v, str)
                }
    fields = schema.get("fields", {})
    if isinstance(fields, dict):
        for field, meta in fields.items():
            if isinstance(meta, dict) and isinstance(meta.get("values"), list):
                lookup.setdefault(field, {}).update({
                    str(v).strip().lower(): v for v in meta["values"] if isinstance(v, str)
                })
    return lookup


def _canonicalize_filter_values(
    collection: str,
    query_filter: dict[str, Any],
    schema_context: Any = None,
) -> None:
    """Canonicalize aliases & exact string casing against known live DB values."""
    cat_lookup = _canonical_categorical_lookup(collection, schema_context)

    def fix_string(field: str, val: str) -> str:
        low = val.strip().lower()
        if field == "department" and low in DEPARTMENT_CANONICAL:
            return DEPARTMENT_CANONICAL[low]
        field_map = cat_lookup.get(field)
        if field_map and low in field_map:
            return field_map[low]
        # Safe universal casing fallbacks for known binary statuses.
        if field == "payment_status":
            if low in ("unpaid", "due", "not paid", "outstanding", "pending"):
                return "Pending"
            if low in ("paid", "completed", "done"):
                return "Paid"
        if field == "status" and collection == "attendance":
            if low == "present":
                return "Present"
            if low == "absent":
                return "Absent"
        if field == "result" and collection == "exams":
            if low in ("pass", "passed"):
                return "Pass"
            if low in ("fail", "failed"):
                return "Fail"
        return val

    for key, value in list(query_filter.items()):
        if key in LOGICAL_OPERATORS and isinstance(value, list):
            for child in value:
                if isinstance(child, dict):
                    _canonicalize_filter_values(collection, child, schema_context)
            continue
        if isinstance(value, str):
            query_filter[key] = fix_string(key, value)
        elif isinstance(value, dict):
            for op in ("$eq", "$ne"):
                if isinstance(value.get(op), str):
                    value[op] = fix_string(key, value[op])
            for op in ("$in", "$nin"):
                if isinstance(value.get(op), list):
                    value[op] = [
                        fix_string(key, item) if isinstance(item, str) else item
                        for item in value[op]
                    ]


def compute_group_output_name(plan: QueryPlan) -> str:
    """Return the exact output metric field name for a group aggregation plan."""
    if plan.group_operation == "count":
        return "count"
    if plan.group_operation == "percentage_where":
        return "percentage"
    if plan.group_operation == "count_distinct":
        return f"count_distinct_{plan.field}"
    return f"{plan.group_operation}_{plan.field}"


def validate_lookup(
    base_collection: str,
    lookup: LookupSpec,
    is_grouped: bool,
    group_by: Optional[str],
    schema_context: Any = None,
) -> None:
    """Validate that a cross-collection lookup uses a verified relationship and safe fields."""
    if lookup.collection not in ALLOWED_COLLECTIONS or lookup.collection == base_collection:
        raise QueryPlanError("Lookup target collection is not allowed.")
    if not _SAFE_IDENT_RE.match(lookup.as_field) or lookup.as_field in INTERNAL_FIELDS:
        raise QueryPlanError("Lookup alias field is invalid.")

    base_schema = _schema_for(base_collection, schema_context) or {}
    target_schema = _schema_for(lookup.collection, schema_context) or {}
    base_fields = set(_field_map(base_schema))
    target_fields = set(_field_map(target_schema))

    if lookup.local_field not in base_fields:
        raise QueryPlanError("Lookup local_field does not exist on base collection.")
    if lookup.foreign_field not in target_fields:
        raise QueryPlanError("Lookup foreign_field does not exist on target collection.")
    if not is_verified_relationship(
        base_collection, lookup.local_field, lookup.collection, lookup.foreign_field
    ):
        raise QueryPlanError(
            f"Lookup relationship {base_collection}.{lookup.local_field} -> "
            f"{lookup.collection}.{lookup.foreign_field} is not verified in the schema."
        )
    if is_grouped and lookup.local_field != group_by:
        raise QueryPlanError("After grouping, lookup local_field must match group_by.")
    if lookup.fields is not None:
        if not 1 <= len(lookup.fields) <= 10:
            raise QueryPlanError("Lookup projection field count is invalid.")
        if any(f not in target_fields or f in INTERNAL_FIELDS for f in lookup.fields):
            raise QueryPlanError("Lookup projection contains unsupported fields.")


def _normalize_projection_input(raw_plan: dict[str, Any]) -> None:
    projection = raw_plan.get("projection")
    if isinstance(projection, dict):
        included: list[str] = []
        for field, value in projection.items():
            if field == "_id" and (value is False or (type(value) is int and value == 0)):
                continue
            if value is not True and not (type(value) is int and value == 1):
                raise QueryPlanError("The projection contains unsupported exclusion or expression values.")
            included.append(field)
        raw_plan["projection"] = included or None


def validate_plan(
    raw_plan: Any,
    max_limit: Optional[int] = None,
    schema_context: Any = None,
) -> QueryPlan:
    """Validate and normalize a raw dict query plan into a typed QueryPlan."""
    if not isinstance(raw_plan, dict):
        raise QueryPlanError("The model did not return a JSON object.")

    raw_plan = dict(raw_plan)
    if "operation" not in raw_plan:
        if raw_plan.get("clarification"):
            raw_plan["operation"] = "find"
        else:
            raise QueryPlanError("The model omitted the query operation.")

    if raw_plan.get("filter") is None or raw_plan.get("filter") == []:
        raw_plan["filter"] = {}
    if raw_plan.get("sort") is None or raw_plan.get("sort") == []:
        raw_plan["sort"] = {}
    if raw_plan.get("having") is None or raw_plan.get("having") == []:
        raw_plan["having"] = {}
    if raw_plan.get("lookup") in (None, {}, "", False, []):
        raw_plan["lookup"] = None
    if raw_plan.get("group_operation") is None:
        raw_plan["group_operation"] = "count"
    if raw_plan.get("limit") is None:
        raw_plan["limit"] = settings.max_query_limit
    if raw_plan.get("offset") is None:
        raw_plan["offset"] = 0
    if raw_plan.get("operation") == "find" and raw_plan.get("group_by"):
        # Resolve internal inconsistency when a small LLM supplies group_by with operation="find".
        raw_plan["operation"] = "group"
    if raw_plan.get("operation") == "find" and raw_plan.get("group_by") is None:
        # Small models occasionally echo a filter/sort field into `field` on find plans;
        # clear it only when operation is explicitly `find` with no grouping/condition.
        if raw_plan.get("condition_value") is None and not raw_plan.get("having"):
            raw_plan["field"] = None
            raw_plan["group_operation"] = "count"
    if raw_plan.get("collection") is None and not raw_plan.get("clarification") and raw_plan.get("explanation"):
        # If the model explained why no collection applies inside `explanation`, surface it as clarification.
        raw_plan["clarification"] = raw_plan["explanation"]

    if isinstance(raw_plan.get("sort"), dict):
        # Coerce float directions like -1.0/1.0 if valid ints.
        cleaned_sort = {}
        for sk, sv in raw_plan["sort"].items():
            if isinstance(sv, str) and sv.lower() in ("asc", "ascending", "1"):
                cleaned_sort[sk] = 1
            elif isinstance(sv, str) and sv.lower() in ("desc", "descending", "-1"):
                cleaned_sort[sk] = -1
            else:
                cleaned_sort[sk] = sv
        raw_plan["sort"] = cleaned_sort

    _normalize_projection_input(raw_plan)

    try:
        plan = QueryPlan.model_validate(raw_plan)
    except ValidationError as exc:
        err = exc.errors()[0]
        loc = ".".join(str(p) for p in err.get("loc", ()))
        raise QueryPlanError(f"Invalid query plan field '{loc}': {err.get('msg', 'validation failed')}") from exc

    if plan.collection is None:
        if plan.clarification:
            if len(plan.clarification) > 600:
                raise QueryPlanError("Clarification text is too long.")
            return plan
        raise QueryPlanError("The plan did not identify a supported collection.")

    if plan.filter:
        _canonicalize_filter_values(plan.collection, plan.filter, schema_context)

    if plan.clarification and (
        plan.operation != "find"
        or plan.filter
        or plan.sort
        or plan.projection
        or plan.group_by
        or plan.field
        or plan.lookup
        or plan.having
    ):
        # If the model produced a concrete executable query AND text, keep the query.
        if not plan.explanation and len(plan.clarification) <= 500:
            plan.explanation = plan.clarification
        plan.clarification = None

    if plan.clarification:
        if len(plan.clarification) > 600:
            raise QueryPlanError("Clarification text is too long.")
        return plan

    limit_cap = max_limit or settings.max_query_limit
    if plan.limit > limit_cap:
        raise QueryPlanError(f"The requested result limit ({plan.limit}) exceeds the maximum ({limit_cap}).")
    if plan.offset > 100000:
        raise QueryPlanError("The requested offset exceeds the configured maximum.")

    schema = _schema_for(plan.collection, schema_context)
    field_map = _field_map(schema or {})
    allowed_fields = set(field_map)
    numeric_fields = _numeric_fields(plan.collection, schema_context)

    filter_error = explain_filter_error(plan.collection, plan.filter, schema_context)
    if filter_error:
        raise QueryPlanError(filter_error)

    if len(plan.sort) > 3:
        raise QueryPlanError("Too many sort fields were requested.")
    if any(direction not in (-1, 1) for direction in plan.sort.values()):
        raise QueryPlanError("Sort directions must be 1 or -1.")

    if plan.projection is not None:
        if plan.operation != "find":
            raise QueryPlanError("Projection is supported only for find operations.")
        if not 1 <= len(plan.projection) <= len(allowed_fields):
            raise QueryPlanError("The projection is invalid.")
        if len(set(plan.projection)) != len(plan.projection) or any(f not in allowed_fields for f in plan.projection):
            raise QueryPlanError("The projection contains unsupported fields.")

    if plan.field is not None and plan.field not in allowed_fields:
        raise QueryPlanError(f"Field '{plan.field}' is not allowed for collection '{plan.collection}'.")
    if plan.group_by is not None and plan.group_by not in allowed_fields:
        raise QueryPlanError(f"group_by field '{plan.group_by}' is not allowed for collection '{plan.collection}'.")

    if plan.operation == "find":
        if any(f not in allowed_fields for f in plan.sort):
            raise QueryPlanError("The sort specification contains an unsupported field.")
        if plan.group_by is not None or plan.field is not None or plan.group_operation != "count":
            raise QueryPlanError("Find operations cannot specify group_by, field, or group_operation.")
        if plan.having:
            raise QueryPlanError("Find operations cannot specify having conditions.")
        if plan.lookup is not None:
            validate_lookup(plan.collection, plan.lookup, False, None, schema_context)

    elif plan.operation in {"count", "sum", "avg", "min", "max"}:
        if plan.sort:
            raise QueryPlanError("Sorting is not applicable to a scalar aggregation result.")
        if plan.offset:
            raise QueryPlanError("Offset is supported only for find, group and distinct queries.")
        if plan.group_by is not None or plan.group_operation != "count":
            raise QueryPlanError("Only group operations may specify group_by or group_operation.")
        if plan.having or plan.lookup is not None:
            raise QueryPlanError("Scalar aggregations cannot specify having or lookup.")
        if plan.operation == "count":
            if plan.field is not None:
                raise QueryPlanError("Count operations do not use a field.")
        else:
            if not plan.field:
                raise QueryPlanError(f"Operation '{plan.operation}' requires a numeric field.")
            if plan.field not in numeric_fields:
                raise QueryPlanError(f"Aggregation field '{plan.field}' must be numeric.")

    elif plan.operation == "group":
        if not plan.group_by:
            raise QueryPlanError("Grouping requires a group_by field.")
        if plan.group_operation == "count":
            if plan.field is not None:
                raise QueryPlanError("Grouped counts do not use a metric field.")
        elif plan.group_operation == "count_distinct":
            if not plan.field:
                raise QueryPlanError("count_distinct requires a field.")
        elif plan.group_operation == "percentage_where":
            if not plan.field:
                raise QueryPlanError("percentage_where requires a field.")
            if plan.condition_value is None or not _is_safe_scalar(plan.condition_value):
                raise QueryPlanError("percentage_where requires a safe scalar condition_value.")
            # Canonicalize condition_value casing (e.g. "present" -> "Present").
            if isinstance(plan.condition_value, str):
                cat_lookup = _canonical_categorical_lookup(plan.collection, schema_context)
                low = plan.condition_value.strip().lower()
                if plan.field in cat_lookup and low in cat_lookup[plan.field]:
                    plan.condition_value = cat_lookup[plan.field][low]
                elif plan.collection == "attendance" and plan.field == "status":
                    plan.condition_value = "Present" if low == "present" else ("Absent" if low == "absent" else plan.condition_value)
        else:
            if not plan.field:
                raise QueryPlanError(f"Grouped '{plan.group_operation}' requires a numeric field.")
            if plan.field not in numeric_fields:
                raise QueryPlanError(f"Grouped aggregation field '{plan.field}' must be numeric.")

        output_name = compute_group_output_name(plan)
        allowed_metric_keys = {plan.group_by, "_id", output_name, "count"}
        if plan.group_operation == "percentage_where":
            allowed_metric_keys.add("matched_count")
        if plan.field:
            allowed_metric_keys.add(plan.field)

        if plan.sort and any(f not in allowed_metric_keys for f in plan.sort):
            raise QueryPlanError("Grouped results may be sorted only by their group key or metric.")
        if plan.having and not validate_having(plan.having, allowed_metric_keys):
            raise QueryPlanError("Grouped having filter contains unsupported fields or operators.")
        if plan.lookup is not None:
            validate_lookup(plan.collection, plan.lookup, True, plan.group_by, schema_context)

    elif plan.operation == "distinct":
        if not plan.field:
            raise QueryPlanError("Distinct queries require a field.")
        if plan.group_by is not None or plan.group_operation != "count":
            raise QueryPlanError("Distinct queries cannot specify group_by or group_operation.")
        if plan.having or plan.lookup is not None:
            raise QueryPlanError("Distinct queries cannot specify having or lookup.")
        if any(f != plan.field for f in plan.sort):
            raise QueryPlanError("Distinct results may be sorted only by the distinct field.")

    if plan.explanation and len(plan.explanation) > 500:
        plan.explanation = plan.explanation[:500]
    return plan


def _scan_for_forbidden_keys(obj: Any, depth: int = 0) -> Optional[str]:
    if depth > 12:
        return "Pipeline nesting depth exceeded."
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str) and key in FORBIDDEN_OPERATOR_SUBSTRINGS:
                return f"Forbidden operator '{key}' detected."
            reason = _scan_for_forbidden_keys(value, depth + 1)
            if reason:
                return reason
    elif isinstance(obj, list):
        for item in obj:
            reason = _scan_for_forbidden_keys(item, depth + 1)
            if reason:
                return reason
    return None


def validate_pipeline(pipeline: list[dict[str, Any]]) -> None:
    """Verify every stage in a backend-built aggregation pipeline is safe and read-only."""
    if not isinstance(pipeline, list) or len(pipeline) > 15:
        raise QueryPlanError("Invalid or overly complex aggregation pipeline.")
    for stage in pipeline:
        if not isinstance(stage, dict) or len(stage) != 1:
            raise QueryPlanError("Each pipeline stage must be a single-key dict.")
        stage_op = next(iter(stage))
        if stage_op not in ALLOWED_PIPELINE_STAGES:
            raise QueryPlanError(f"Pipeline stage '{stage_op}' is not allowed.")
        if stage_op == "$lookup":
            spec = stage["$lookup"]
            if not isinstance(spec, dict) or spec.get("from") not in ALLOWED_COLLECTIONS:
                raise QueryPlanError("Lookup targets an unauthorized collection.")
            if "pipeline" in spec:
                raise QueryPlanError("Arbitrary sub-pipelines inside $lookup are not permitted.")
        forbidden = _scan_for_forbidden_keys(stage)
        if forbidden:
            raise QueryPlanError(forbidden)
