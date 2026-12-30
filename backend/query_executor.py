"""Safe, read-only MongoDB query executor and history logger.

Constructs all aggregation pipelines in Python from validated QueryPlan objects,
verifies every stage with `validate_pipeline`, enforces server-side timeouts
and result limits, hides internal fields (`_id`, `seed_source`), and cleanly
serializes results for JSON responses.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any, Callable, Optional

from bson import ObjectId
from pymongo.errors import PyMongoError

from .config import settings
from .query_validator import (
    NUMERIC_FIELDS,
    QueryPlan,
    QueryPlanError,
    compute_group_output_name,
    validate_filter,
    validate_pipeline,
    validate_plan,
)
from .schema import INTERNAL_FIELDS


logger = logging.getLogger("multilingual_nosql.query_executor")


def serialize_value(value: Any) -> Any:
    """Recursively convert BSON/date/float types into JSON-safe values.

    Only strips `seed_source` here; find queries explicitly project `_id: 0`,
    while grouped aggregation results MUST preserve `_id` (the group key).
    """
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, dict):
        return {
            key: serialize_value(item)
            for key, item in value.items()
            if key != "seed_source"
        }
    if isinstance(value, list):
        return [serialize_value(item) for item in value]
    return value


def _build_lookup_stages(lookup_spec: dict[str, Any], local_field_expr: str) -> list[dict[str, Any]]:
    """Build safe backend-owned `$lookup` + flatten projection stages."""
    as_field = lookup_spec["as_field"]
    stages: list[dict[str, Any]] = [
        {
            "$lookup": {
                "from": lookup_spec["collection"],
                "localField": local_field_expr,
                "foreignField": lookup_spec["foreign_field"],
                "as": as_field,
            }
        },
        {
            "$unwind": {
                "path": f"${as_field}",
                "preserveNullAndEmptyArrays": True,
            }
        },
    ]
    return stages


def _numeric_fields_for(collection_name: str, schema_context: Any) -> set[str]:
    schema_def = None
    if isinstance(schema_context, dict):
        schema_def = schema_context.get(collection_name)
    elif isinstance(schema_context, list):
        schema_def = next(
            (item for item in schema_context if isinstance(item, dict) and item.get("collection") == collection_name),
            None,
        )
    if isinstance(schema_def, dict) and isinstance(schema_def.get("numeric_fields"), list):
        return set(schema_def["numeric_fields"])
    return NUMERIC_FIELDS.get(collection_name, set())


def _field_type_for(collection_name: str, field_name: str, schema_context: Any) -> Optional[str]:
    schema_def = None
    if isinstance(schema_context, dict):
        schema_def = schema_context.get(collection_name)
    elif isinstance(schema_context, list):
        schema_def = next(
            (item for item in schema_context if isinstance(item, dict) and item.get("collection") == collection_name),
            None,
        )
    if isinstance(schema_def, dict):
        meta = (schema_def.get("fields") or {}).get(field_name)
        if isinstance(meta, dict):
            return meta.get("type")
    return None


def execute_find_query(
    collection_provider: Callable[[str], Any],
    collection_name: str,
    mongo_filter: dict[str, Any],
    limit: Optional[int] = None,
    sort: Optional[dict[str, int]] = None,
    projection: Optional[dict[str, int]] = None,
    offset: int = 0,
    lookup: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]]]:
    """Execute a bounded read-only find query (or lookup-enriched pipeline)."""
    collection = collection_provider(collection_name)
    if collection is None:
        raise ValueError("Invalid collection")

    effective_limit = min(max(int(limit if limit is not None else settings.max_query_limit), 1), settings.max_query_limit)
    effective_offset = max(int(offset or 0), 0)

    if lookup:
        pipeline: list[dict[str, Any]] = [{"$match": mongo_filter}]
        if sort:
            pipeline.append({"$sort": sort})
        if effective_offset:
            pipeline.append({"$skip": effective_offset})
        pipeline.append({"$limit": effective_limit})
        pipeline.extend(_build_lookup_stages(lookup, lookup["local_field"]))

        as_field = lookup["as_field"]
        proj: dict[str, Any] = {"_id": 0, "seed_source": 0}
        if projection:
            # Explicit inclusion projection + joined fields
            proj = {k: v for k, v in projection.items() if k not in INTERNAL_FIELDS}
            proj["_id"] = 0
            if lookup.get("fields"):
                for jf in lookup["fields"]:
                    proj[f"{as_field}.{jf}"] = 1
            else:
                proj[as_field] = 1
        else:
            if lookup.get("fields"):
                # Cannot mix inclusion and exclusion for sibling fields in MongoDB $project;
                # exclude internal fields inside the joined sub-object via clean exclusion.
                proj = {"_id": 0, "seed_source": 0, f"{as_field}._id": 0, f"{as_field}.seed_source": 0}
            else:
                proj = {"_id": 0, "seed_source": 0, f"{as_field}._id": 0, f"{as_field}.seed_source": 0}
        pipeline.append({"$project": proj})

        validate_pipeline(pipeline)
        raw_results = list(collection.aggregate(pipeline, maxTimeMS=settings.mongo_timeout_ms))
        results = [serialize_value(doc) for doc in raw_results]
        if lookup.get("fields"):
            allowed_joined = set(lookup["fields"])
            for doc in results:
                if isinstance(doc.get(as_field), dict):
                    doc[as_field] = {
                        k: v for k, v in doc[as_field].items() if k in allowed_joined
                    }
        return results, pipeline

    effective_projection: dict[str, int]
    if projection:
        has_inclusion = any(v == 1 for k, v in projection.items() if k != "_id")
        if has_inclusion:
            effective_projection = {k: 1 for k, v in projection.items() if v == 1 and k not in INTERNAL_FIELDS}
            effective_projection["_id"] = 0
        else:
            effective_projection = {"_id": 0, "seed_source": 0}
    else:
        effective_projection = {"_id": 0, "seed_source": 0}

    cursor = collection.find(mongo_filter, effective_projection)
    if hasattr(cursor, "max_time_ms"):
        cursor = cursor.max_time_ms(settings.mongo_timeout_ms)
    if sort:
        cursor = cursor.sort(list(sort.items()))
    if effective_offset:
        cursor = cursor.skip(effective_offset)
    cursor = cursor.limit(effective_limit)

    return [serialize_value(doc) for doc in cursor], None


def build_aggregation_pipeline(
    collection_name: str,
    validated_plan: QueryPlan,
    schema_context: Any = None,
) -> list[dict[str, Any]]:
    """Construct a safe, validated MongoDB aggregation pipeline from a QueryPlan."""
    mongo_filter = validated_plan.filter
    operation = validated_plan.operation
    field = validated_plan.field
    group_by = validated_plan.group_by
    group_operation = validated_plan.group_operation
    limit = min(max(int(validated_plan.limit), 1), settings.max_query_limit)
    offset = max(int(validated_plan.offset), 0)
    numeric_fields = _numeric_fields_for(collection_name, schema_context)

    pipeline: list[dict[str, Any]] = [{"$match": mongo_filter}]

    if operation == "count":
        pipeline.append({"$count": "count"})

    elif operation in {"sum", "avg", "min", "max"}:
        if not field or field not in numeric_fields:
            raise QueryPlanError("This operation requires a numeric field supported by the selected collection.")
        accumulator = {"sum": "$sum", "avg": "$avg", "min": "$min", "max": "$max"}[operation]
        output_name = f"{operation}_{field}"
        pipeline.append({"$group": {"_id": None, output_name: {accumulator: f"${field}"}}})
        pipeline.append({"$project": {"_id": 0, output_name: 1}})

    elif operation == "group":
        if not group_by:
            raise QueryPlanError("Grouping requires a group_by field.")
        output_name = compute_group_output_name(validated_plan)

        if group_operation == "count":
            pipeline.append({"$group": {"_id": f"${group_by}", "count": {"$sum": 1}}})
        elif group_operation == "count_distinct":
            if not field:
                raise QueryPlanError("count_distinct requires a field.")
            pipeline.append({
                "$group": {
                    "_id": f"${group_by}",
                    "_distinct_vals": {"$addToSet": f"${field}"},
                    "count": {"$sum": 1},
                }
            })
            pipeline.append({
                "$addFields": {
                    output_name: {"$size": "$_distinct_vals"},
                }
            })
            pipeline.append({"$project": {"_distinct_vals": 0}})
        elif group_operation == "percentage_where":
            if not field:
                raise QueryPlanError("percentage_where requires a field.")
            cond_val = validated_plan.condition_value
            match_expr = (
                {"$eq": [{"$toLower": {"$ifNull": [f"${field}", ""]}}, cond_val.lower()]}
                if isinstance(cond_val, str)
                else {"$eq": [f"${field}", cond_val]}
            )
            pipeline.append({
                "$group": {
                    "_id": f"${group_by}",
                    "count": {"$sum": 1},
                    "matched_count": {"$sum": {"$cond": [match_expr, 1, 0]}},
                }
            })
            pipeline.append({
                "$addFields": {
                    "percentage": {
                        "$cond": [
                            {"$gt": ["$count", 0]},
                            {"$multiply": [{"$divide": ["$matched_count", "$count"]}, 100]},
                            0,
                        ]
                    }
                }
            })
        else:
            if not field or field not in numeric_fields:
                raise QueryPlanError("Grouped metric must use a supported numeric field.")
            accumulator = {"sum": "$sum", "avg": "$avg", "min": "$min", "max": "$max"}[group_operation]
            pipeline.append({
                "$group": {
                    "_id": f"${group_by}",
                    output_name: {accumulator: f"${field}"},
                    "count": {"$sum": 1},
                }
            })

        if validated_plan.having:
            translated_having = {
                ("_id" if k == group_by else k): v
                for k, v in validated_plan.having.items()
            }
            pipeline.append({"$match": translated_having})

        if validated_plan.sort:
            group_sort = {}
            for sort_field, direction in validated_plan.sort.items():
                out_key = "_id" if sort_field == group_by else sort_field
                group_sort[out_key] = direction
            pipeline.append({"$sort": group_sort})
        else:
            pipeline.append({"$sort": {output_name: -1}})

        if offset:
            pipeline.append({"$skip": offset})
        pipeline.append({"$limit": limit})

        if validated_plan.lookup is not None:
            lookup_dict = validated_plan.lookup.model_dump()
            pipeline.extend(_build_lookup_stages(lookup_dict, "_id"))
            as_field = lookup_dict["as_field"]
            if lookup_dict.get("fields"):
                proj: dict[str, Any] = {
                    "_id": 1,
                    "count": 1,
                    output_name: 1,
                }
                if group_operation == "percentage_where":
                    proj["matched_count"] = 1
                for jf in lookup_dict["fields"]:
                    proj[f"{as_field}.{jf}"] = 1
                pipeline.append({"$project": proj})
            else:
                pipeline.append({"$project": {f"{as_field}._id": 0, f"{as_field}.seed_source": 0}})

    elif operation == "distinct":
        if not field:
            raise QueryPlanError("Distinct queries require a supported field.")
        if _field_type_for(collection_name, field, schema_context) == "array":
            pipeline.append({"$unwind": {"path": f"${field}", "preserveNullAndEmptyArrays": True}})
        pipeline.append({"$group": {"_id": f"${field}"}})
        pipeline.append({"$sort": {"_id": validated_plan.sort.get(field, 1)}})
        if offset:
            pipeline.append({"$skip": offset})
        pipeline.append({"$limit": limit})
        pipeline.append({"$project": {"_id": 0, "value": "$_id"}})

    else:
        raise QueryPlanError(f"Unsupported aggregation operation: {operation}")

    validate_pipeline(pipeline)
    return pipeline


def execute_general_aggregation(
    collection_provider: Callable[[str], Any],
    collection_name: str,
    plan: dict[str, Any] | QueryPlan,
    schema_context: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate a plan, build its safe aggregation pipeline, and execute it."""
    validated_plan = (
        plan
        if isinstance(plan, QueryPlan)
        else validate_plan(plan, schema_context=schema_context)
    )
    if validated_plan.collection != collection_name:
        raise ValueError("Plan collection does not match the execution target")
    if not validate_filter(collection_name, validated_plan.filter, schema_context):
        raise ValueError("Unsupported aggregation filter")

    collection = collection_provider(collection_name)
    if collection is None:
        raise ValueError("Invalid collection")

    pipeline = build_aggregation_pipeline(collection_name, validated_plan, schema_context)
    results = list(collection.aggregate(pipeline, maxTimeMS=settings.mongo_timeout_ms))
    if validated_plan.operation == "count" and not results:
        results = [{"count": 0}]

    return [serialize_value(record) for record in results], pipeline


def save_query_history(
    history_collection,
    question: str,
    collection: str,
    query_type: str,
    mongo_filter: dict[str, Any],
    record_count: int,
    plan_source: str = "ollama",
    detected_language: str = "en",
) -> None:
    """Persist query metadata to query_history without breaking read-only deployments."""
    try:
        history_collection.insert_one({
            "question": question,
            "collection": collection,
            "query_type": query_type,
            "mongo_filter": mongo_filter,
            "record_count": record_count,
            "plan_source": plan_source,
            "language": detected_language,
            "created_at": datetime.now().isoformat(),
        })
    except PyMongoError as exc:
        logger.warning("Could not write query history (continuing safely): %s", type(exc).__name__)
    except Exception as exc:
        logger.warning("Unexpected error writing query history: %s", type(exc).__name__)
