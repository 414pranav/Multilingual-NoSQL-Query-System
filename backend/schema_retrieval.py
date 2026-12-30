"""Semantic schema retrieval (ChromaDB RAG) with live MongoDB schema discovery.

Key design goals:
- Cache the ChromaDB PersistentClient and collection handle for low latency.
- Cache live MongoDB field/type/enum discovery for `schema_cache_ttl_seconds`.
- Retrieve the top-K semantically relevant collections using ChromaDB, plus
  connected collections along verified relationships when multi-collection
  context is useful — without blindly dumping every collection.
- Exclude internal fields (`_id`, `seed_source`) so the LLM never queries them.
- Gracefully fall back to canonical schemas when ChromaDB or MongoDB is offline.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date, datetime
from numbers import Real
from typing import Any, Callable, Optional

try:
    import chromadb
except Exception:
    chromadb = None

from .config import settings
from .schema import (
    ALLOWED_COLLECTIONS,
    CATEGORICAL_FIELDS,
    INTERNAL_FIELDS,
    relationships_for_collections,
    schemas,
)


logger = logging.getLogger("multilingual_nosql.schema_retrieval")

_lock = threading.Lock()
_chroma_client: Any = None
_chroma_path_loaded: Optional[str] = None
_live_schema_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def reset_caches() -> None:
    """Clear cached Chroma client and live schema cache (useful in tests/sync)."""
    global _chroma_client, _chroma_path_loaded
    with _lock:
        _chroma_client = None
        _chroma_path_loaded = None
        _live_schema_cache.clear()


def get_chroma_collection(create: bool = True):
    """Return the cached ChromaDB collection handle, or None if unavailable."""
    global _chroma_client, _chroma_path_loaded
    if chromadb is None:
        return None
    with _lock:
        try:
            if _chroma_client is None or _chroma_path_loaded != settings.chroma_path:
                _chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
                _chroma_path_loaded = settings.chroma_path
            if create:
                return _chroma_client.get_or_create_collection(name=settings.chroma_collection)
            return _chroma_client.get_collection(name=settings.chroma_collection)
        except Exception as exc:
            logger.warning("ChromaDB unavailable: %s", type(exc).__name__)
            return None


def _python_field_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, Real):
        return "number"
    if isinstance(value, (datetime, date)):
        return "date"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _extract_description(canonical_fields: dict, field_name: str) -> str:
    meta = canonical_fields.get(field_name)
    if isinstance(meta, dict):
        return meta.get("description", "Observed in live MongoDB records")
    if isinstance(meta, str):
        return meta
    return "Observed in live MongoDB records"


def _sample_documents(collection, sample_limit: int) -> list[dict]:
    """Fetch a bounded, representative sample of documents with server timeout."""
    try:
        cursor = collection.aggregate(
            [{"$sample": {"size": sample_limit}}, {"$project": {"_id": 0}}],
            maxTimeMS=settings.mongo_timeout_ms,
        )
        return list(cursor)
    except Exception:
        # Fallback for fake collections or environments without $sample support.
        cursor = collection.find({}, {"_id": 0}).limit(sample_limit)
        if hasattr(cursor, "max_time_ms"):
            cursor = cursor.max_time_ms(settings.mongo_timeout_ms)
        return list(cursor)


def inspect_live_schema(schema: dict[str, Any], collection) -> dict[str, Any]:
    """Inspect a live MongoDB collection to discover actual fields, types, and values."""
    name = schema["collection"]
    documents = _sample_documents(collection, settings.schema_sample_limit)
    if not documents:
        return {**schema, "schema_source": "canonical"}

    field_values: dict[str, list[Any]] = {}
    for document in documents:
        if not isinstance(document, dict):
            continue
        for field, value in document.items():
            if (
                not isinstance(field, str)
                or field in INTERNAL_FIELDS
                or "." in field
                or field.startswith("$")
            ):
                continue
            field_values.setdefault(field, []).append(value)

    if not field_values:
        return {**schema, "schema_source": "canonical"}

    canonical_fields = schema.get("fields", {})
    field_descriptions: dict[str, dict[str, Any]] = {}
    numeric_fields: list[str] = []
    categorical_values: dict[str, list[Any]] = {}

    for field, values in field_values.items():
        non_null = [v for v in values if v is not None]
        has_null = any(v is None for v in values)
        observed_types = sorted({_python_field_type(v) for v in non_null})
        if not observed_types:
            field_type = "mixed"
        elif len(observed_types) == 1:
            field_type = observed_types[0]
        else:
            field_type = "mixed"

        meta: dict[str, Any] = {
            "description": _extract_description(canonical_fields, field),
            "type": field_type,
        }
        if has_null:
            meta["nullable"] = True
        field_descriptions[field] = meta
        if field_type == "number":
            numeric_fields.append(field)

    # Fetch exact low-cardinality distinct values for configured categorical fields.
    if hasattr(collection, "distinct"):
        for cat_field in CATEGORICAL_FIELDS.get(name, ()):
            if cat_field not in field_descriptions:
                continue
            try:
                distinct_vals = collection.distinct(cat_field)
                clean_vals = [
                    v for v in distinct_vals
                    if isinstance(v, (str, int, float, bool)) and v is not None
                ]
                if 1 <= len(clean_vals) <= 30:
                    sorted_vals = sorted(clean_vals, key=lambda x: str(x).lower())
                    categorical_values[cat_field] = sorted_vals
                    field_descriptions[cat_field]["values"] = sorted_vals
            except Exception as exc:
                logger.debug("Distinct lookup skipped for %s.%s: %s", name, cat_field, type(exc).__name__)

    return {
        **schema,
        "fields": field_descriptions,
        "numeric_fields": sorted(numeric_fields),
        "categorical_values": categorical_values,
        "schema_source": "mongodb_sample",
    }


def _get_live_schema(schema: dict[str, Any], collection_provider: Callable[[str], Any]) -> dict[str, Any]:
    name = schema["collection"]
    now = time.monotonic()
    with _lock:
        cached = _live_schema_cache.get(name)
        if cached and (now - cached[0]) < settings.schema_cache_ttl_seconds:
            return cached[1]
    try:
        enriched = inspect_live_schema(schema, collection_provider(name))
    except Exception as exc:
        logger.warning("Live schema discovery failed for %s: %s", name, type(exc).__name__)
        return {**schema, "schema_source": "canonical"}
    with _lock:
        _live_schema_cache[name] = (now, enriched)
    return enriched


def _parse_chroma_collection_name(document: Any, metadata: Any) -> Optional[str]:
    if isinstance(metadata, dict) and metadata.get("collection") in schemas:
        return metadata["collection"]
    if isinstance(document, str):
        try:
            parsed = json.loads(document)
            if isinstance(parsed, dict) and parsed.get("collection") in schemas:
                return parsed["collection"]
        except json.JSONDecodeError:
            for line in document.splitlines():
                if line.lower().startswith("collection:"):
                    candidate = line.split(":", 1)[1].strip()
                    if candidate in schemas:
                        return candidate
    elif isinstance(document, dict) and document.get("collection") in schemas:
        return document["collection"]
    return None


def _rank_collections_semantically(query_text: str, top_k: int) -> list[tuple[str, float]]:
    """Query ChromaDB and return ranked (collection_name, distance) pairs."""
    collection = get_chroma_collection(create=False)
    if collection is None:
        return []
    try:
        count = collection.count()
        if not count:
            return []
        result = collection.query(
            query_texts=[query_text],
            n_results=min(max(top_k, 1), count),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        logger.warning("ChromaDB query failed: %s", type(exc).__name__)
        return []

    ranked: list[tuple[str, float]] = []
    seen: set[str] = set()
    docs_batch = (result.get("documents") or [[]])[0]
    metas_batch = (result.get("metadatas") or [[None] * len(docs_batch)])[0]
    dists_batch = (result.get("distances") or [[0.0] * len(docs_batch)])[0]
    for doc, meta, dist in zip(docs_batch, metas_batch, dists_batch):
        name = _parse_chroma_collection_name(doc, meta)
        if name and name not in seen:
            seen.add(name)
            ranked.append((name, float(dist) if dist is not None else 0.0))
    return ranked


def _expand_with_related_collections(selected: list[str], max_total: int) -> list[str]:
    """Include direct relationship neighbors (e.g., students) for join-capable planning."""
    result = list(selected)
    for rel in relationships_for_collections(set(selected)):
        if len(result) >= max_total:
            break
        for endpoint in (rel["from"]["collection"], rel["to"]["collection"]):
            if endpoint in ALLOWED_COLLECTIONS and endpoint not in result:
                result.append(endpoint)
                if len(result) >= max_total:
                    break
    return result


def retrieve_relevant_schemas(
    question: str,
    n_results: Optional[int] = None,
    collection_provider: Optional[Callable[[str], Any]] = None,
    search_query: Optional[str] = None,
    include_related: bool = True,
) -> list[dict[str, Any]]:
    """Retrieve semantically relevant schemas enriched with live MongoDB metadata.

    Parameters
    ----------
    question:
        Original user question (in any supported language).
    n_results:
        Maximum primary collections to pull from ChromaDB (defaults to settings.schema_top_k).
    collection_provider:
        Optional callable returning a PyMongo collection handle for live field/type/value discovery.
    search_query:
        Optional English/normalized semantic query text (helps ChromaDB's English embedding model
        retrieve accurate schemas for Hindi/Marathi/mixed-script questions).
    include_related:
        When True, expands selected collections with verified relationship neighbors so the LLM
        can plan safe cross-collection `$lookup` queries (e.g., attendance + students).
    """
    top_k = n_results if n_results is not None else settings.schema_top_k
    top_k = max(1, min(top_k, len(ALLOWED_COLLECTIONS)))

    effective_query = (search_query or question or "").strip()
    ranked: list[tuple[str, float]] = []
    if effective_query:
        ranked = _rank_collections_semantically(effective_query, top_k)

    selected_names = [name for name, _ in ranked]
    scores = {name: round(dist, 4) for name, dist in ranked}
    retrieval_source = "chromadb" if selected_names else "canonical_fallback"

    if not selected_names:
        selected_names = list(ALLOWED_COLLECTIONS)
    elif include_related and top_k < len(ALLOWED_COLLECTIONS):
        selected_names = _expand_with_related_collections(
            selected_names,
            max_total=min(max(top_k, 3), len(ALLOWED_COLLECTIONS)),
        )

    output: list[dict[str, Any]] = []
    for name in selected_names:
        base = schemas[name]
        if collection_provider is not None:
            enriched = _get_live_schema(base, collection_provider)
        else:
            enriched = {**base, "schema_source": "canonical"}
        enriched = dict(enriched)
        enriched["retrieval_source"] = retrieval_source
        if name in scores:
            enriched["retrieval_distance"] = scores[name]
        output.append(enriched)
    return output


def retrieve_schemas(
    question: str,
    collection_name: Optional[str] = None,
    collection_provider: Optional[Callable[[str], Any]] = None,
) -> list[dict[str, Any]]:
    """Retrieve schema(s) for a question, prioritizing a specific collection if given."""
    retrieved = retrieve_relevant_schemas(
        question,
        n_results=settings.schema_top_k,
        collection_provider=collection_provider,
    )
    if collection_name and collection_name in schemas:
        if not any(item["collection"] == collection_name for item in retrieved):
            target = (
                _get_live_schema(schemas[collection_name], collection_provider)
                if collection_provider is not None
                else {**schemas[collection_name], "schema_source": "canonical"}
            )
            retrieved.insert(0, target)
    return retrieved
