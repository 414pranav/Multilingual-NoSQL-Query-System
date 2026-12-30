"""Synchronize canonical and live MongoDB collection schemas into ChromaDB."""

import json
import logging
from typing import Callable, Optional

try:
    import chromadb
except Exception:
    chromadb = None

from .config import settings
from .schema import ALLOWED_COLLECTIONS, relationships_for_collections, schemas


logger = logging.getLogger("multilingual_nosql.schema_store")


def build_schema_document(schema: dict) -> str:
    """Render a rich semantic document for embedding in ChromaDB."""
    name = schema.get("collection", "")
    lines = [
        f"Collection: {name}",
        f"Description: {schema.get('description', '')}",
    ]
    if schema.get("keywords"):
        lines.append(f"Keywords: {schema['keywords']}")
    if schema.get("notes"):
        lines.append(f"Notes: {schema['notes']}")

    fields = schema.get("fields", {})
    if isinstance(fields, dict):
        field_parts = []
        for field_name, meta in fields.items():
            if isinstance(meta, dict):
                desc = meta.get("description", "")
                ftype = meta.get("type", "unknown")
                vals = meta.get("values")
                suffix = f" values={vals[:12]}" if vals else ""
                field_parts.append(f"{field_name} ({ftype}): {desc}{suffix}")
            else:
                field_parts.append(f"{field_name}: {meta}")
        lines.append("Fields: " + "; ".join(field_parts))

    rels = relationships_for_collections({name})
    if rels:
        rel_texts = [r.get("description", "") for r in rels if r.get("description")]
        if rel_texts:
            lines.append("Relationships: " + " ".join(rel_texts))
    return "\n".join(lines)


def store_schemas(collection_provider: Optional[Callable[[str], object]] = None) -> int:
    """Upsert canonical (and optionally live-enriched) schemas into ChromaDB."""
    if chromadb is None:
        logger.warning("chromadb is not installed; skipping schema store sync")
        return 0

    from .schema_retrieval import get_chroma_collection, inspect_live_schema

    collection = get_chroma_collection(create=True)
    if collection is None:
        return 0

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for name in ALLOWED_COLLECTIONS:
        base_schema = schemas[name]
        effective = base_schema
        if collection_provider is not None:
            try:
                effective = inspect_live_schema(base_schema, collection_provider(name))
            except Exception as exc:
                logger.warning("Live inspection skipped for %s during sync: %s", name, type(exc).__name__)
        ids.append(name)
        documents.append(build_schema_document(effective))
        metadatas.append({
            "collection": name,
            "schema_source": effective.get("schema_source", "canonical"),
            "schema_json": json.dumps(effective, ensure_ascii=False),
        })

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return collection.count()


if __name__ == "__main__":
    from .database import database_manager

    try:
        database_manager.ping()
        count = store_schemas(collection_provider=database_manager.allowed_collection)
        print(f"Synchronized {count} live-enriched schemas into ChromaDB.")
    except Exception:
        count = store_schemas()
        print(f"Synchronized {count} canonical schemas into ChromaDB (MongoDB offline).")
