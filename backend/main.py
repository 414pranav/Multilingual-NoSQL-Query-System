"""FastAPI backend for the Multilingual NoSQL Query System.

Orchestrates the end-to-end RAG + LLM query pipeline:
    User Question
      -> Prompt-Injection Guard
      -> Multilingual Language Understanding (language detection + English RAG hint)
      -> Semantic Schema Retrieval (ChromaDB top-K + live MongoDB types/values)
      -> LLM Query Planning (strict JSON QueryPlan with retry feedback)
      -> Query Validation & Security Allowlisting
      -> Read-Only MongoDB Execution (with server timeouts & verified $lookup)
      -> Grounded Natural Language Answer Generation (in the user's language)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import requests
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from pymongo import DESCENDING
from pymongo.errors import PyMongoError

from .analytics import (
    detect_collection,
    detect_query_type,
    fallback_request_is_explicitly_unfiltered,
    generate_filter,
    generate_rule_fallback_plan,
    normalize_multilingual_question,
    question_has_unparsed_filter_clause,
    question_has_unresolved_constraint,
)
from .auth import (
    authenticate,
    bearer_scheme,
    create_token,
    get_current_user,
    revoke_token,
    signer,
)
from .config import configure_logging, settings
from .database import database_manager
from .language_understanding import analyze_question
from .query_executor import (
    execute_find_query as _executor_find_query,
    execute_general_aggregation as _executor_general_aggregation,
    save_query_history as _save_history,
)
from .query_planner import (
    NUMERIC_FIELDS,
    QueryPlan,
    QueryPlanError,
    generate_answer,
    generate_structured_plan as llm_generate_structured_plan,
    grounded_fallback_answer,
    validate_filter,
    validate_plan,
)
from .query_validator import check_prompt_injection
from .schema import ALLOWED_COLLECTIONS, relationships, schemas as CANONICAL_SCHEMAS
from .schema_retrieval import (
    get_chroma_collection,
    reset_caches as reset_schema_caches,
    retrieve_relevant_schemas,
    retrieve_schemas,
)
from .schema_store import store_schemas


configure_logging()
logger = logging.getLogger("multilingual_nosql")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Manage MongoDB startup checks, index creation, and clean shutdown."""
    try:
        database_manager.ping()
        database_manager.initialize_indexes()
        logger.info("MongoDB connected and indexes initialized.")
    except Exception as exc:
        logger.warning("Startup warning: MongoDB unavailable: %s", type(exc).__name__)
    yield
    database_manager.close()


app = FastAPI(
    title="Multilingual NoSQL Query System",
    description="Multilingual LLM-powered Natural Language to Read-Only MongoDB Query System",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

# Collection handles (kept at module scope for easy testing & dependency overriding).
students_collection = database_manager.collection("students")
teachers_collection = database_manager.collection("teachers")
courses_collection = database_manager.collection("courses")
attendance_collection = database_manager.collection("attendance")
fees_collection = database_manager.collection("fees")
exams_collection = database_manager.collection("exams")
history_collection = database_manager.collection("query_history")

SCHEMAS = {
    name: {
        "collection": name,
        "description": definition["description"],
        "fields": list(definition["fields"]),
    }
    for name, definition in CANONICAL_SCHEMAS.items()
}


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=settings.max_question_length)


class QueryPageRequest(BaseModel):
    plan: dict[str, Any]
    offset: int = Field(default=0, ge=0, le=100000)
    limit: int = Field(default=settings.max_query_limit, ge=1, le=settings.max_query_limit)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1, max_length=200)


# =========================================================
# COLLECTION & COMPATIBILITY WRAPPERS
# =========================================================

def get_collection(name: str):
    """Return an allowlisted MongoDB collection handle."""
    collections = {
        "students": students_collection,
        "teachers": teachers_collection,
        "courses": courses_collection,
        "attendance": attendance_collection,
        "fees": fees_collection,
        "exams": exams_collection,
    }
    return collections.get(name)


def retrieve_schema(
    question: str,
    collection: Optional[str] = None,
    schema_context: Optional[list[dict[str, Any]]] = None,
):
    """Return the retrieved schema definition for a specific collection."""
    if schema_context and collection:
        for schema in schema_context:
            if schema.get("collection") == collection:
                return schema
    target = collection or detect_collection(question)
    return retrieve_schemas(question, target, collection_provider=get_collection)


def generate_structured_plan(
    question: str,
    schema_context: Optional[list[dict[str, Any]]] = None,
    normalized_hint: Optional[str] = None,
    detected_language: Optional[str] = None,
) -> QueryPlan:
    return llm_generate_structured_plan(
        question,
        schema_context=schema_context,
        normalized_hint=normalized_hint,
        detected_language=detected_language,
    )


def execute_find_query(
    collection_name: str,
    mongo_filter: dict[str, Any],
    limit: Optional[int] = None,
    sort: Optional[dict[str, int]] = None,
    projection: Optional[dict[str, int]] = None,
    offset: int = 0,
    lookup: Optional[dict[str, Any]] = None,
):
    """Execute a bounded read-only find query (returns list of records)."""
    results, _ = _executor_find_query(
        get_collection,
        collection_name,
        mongo_filter,
        limit=limit,
        sort=sort,
        projection=projection,
        offset=offset,
        lookup=lookup,
    )
    return results


def execute_general_aggregation(
    collection_name: str,
    plan: dict[str, Any] | QueryPlan,
    schema_context: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return _executor_general_aggregation(
        get_collection,
        collection_name,
        plan,
        schema_context=schema_context,
    )


def save_query_history(
    question: str,
    collection: str,
    query_type: str,
    mongo_filter: dict[str, Any],
    record_count: int,
    plan_source: str = "ollama",
    detected_language: str = "en",
) -> None:
    _save_history(
        history_collection,
        question,
        collection,
        query_type,
        mongo_filter,
        record_count,
        plan_source=plan_source,
        detected_language=detected_language,
    )


# =========================================================
# PUBLIC & AUTH ENDPOINTS
# =========================================================

@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Multilingual NoSQL Project API is running", "version": "2.0.0"}


@app.post("/auth/login")
def login(request: LoginRequest) -> dict[str, str]:
    if not authenticate(request.username, request.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"access_token": create_token(request.username), "token_type": "bearer"}


@app.post("/auth/logout")
def logout(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme)) -> dict[str, str]:
    if credentials is not None:
        try:
            raw = signer.unsign(credentials.credentials, max_age=settings.session_ttl_seconds).decode("utf-8")
            revoke_token(raw)
        except Exception:
            pass
    return {"message": "Logged out"}


def _check_ollama_status() -> dict[str, Any]:
    tags_url = settings.ollama_url.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        resp = requests.get(tags_url, timeout=2)
        if resp.status_code == 200:
            models = [m.get("name") for m in resp.json().get("models", []) if isinstance(m, dict)]
            return {"reachable": True, "configured_model": settings.ollama_model, "model_available": settings.ollama_model in models}
    except Exception:
        pass
    return {"reachable": False, "configured_model": settings.ollama_model, "model_available": False}


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        database_manager.ping()
    except Exception:
        raise HTTPException(status_code=503, detail="MongoDB is unavailable")

    chroma_col = get_chroma_collection(create=False)
    chroma_status = "ready" if chroma_col is not None else "unavailable"
    return {
        "status": "healthy",
        "mongodb": "connected",
        "ollama_model": settings.ollama_model,
        "chromadb": chroma_status,
    }


@app.get("/health/details")
def health_details(_: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Authenticated diagnostic status for MongoDB, Ollama, and ChromaDB."""
    mongo_ok = False
    try:
        mongo_ok = database_manager.ping()
    except Exception:
        pass
    chroma_col = get_chroma_collection(create=False)
    chroma_count = 0
    if chroma_col is not None:
        try:
            chroma_count = chroma_col.count()
        except Exception:
            pass
    return {
        "mongodb": "connected" if mongo_ok else "unavailable",
        "ollama": _check_ollama_status(),
        "chromadb": {"status": "ready" if chroma_col is not None else "unavailable", "indexed_schemas": chroma_count},
    }


# =========================================================
# SCHEMA DISCOVERY & SYNC ENDPOINTS
# =========================================================

@app.get("/schema")
def get_schema(_: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Return live-enriched schemas and verified relationships."""
    live = retrieve_relevant_schemas(
        "",
        n_results=len(ALLOWED_COLLECTIONS),
        collection_provider=get_collection,
        include_related=False,
    )
    return {"collections": live, "relationships": relationships}


@app.post("/schema/sync")
def sync_schema_store(_: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Refresh live schema metadata cache and re-index ChromaDB."""
    reset_schema_caches()
    count = store_schemas(collection_provider=get_collection)
    return {"message": "Schema store synchronized", "indexed_collections": count}


# =========================================================
# MAIN NATURAL LANGUAGE QUERY ENDPOINT
# =========================================================

def _attempt_offline_fallback(
    question: str,
    normalized_hint: str,
    detected_language: str,
) -> QueryPlan:
    collection_name = detect_collection(normalized_hint) or detect_collection(question)
    if collection_name is None:
        raise HTTPException(
            status_code=422,
            detail="I could not identify a relevant college database collection. Please clarify what records you need.",
        )

    fallback_data = generate_rule_fallback_plan(normalized_hint or question, collection_name)
    try:
        plan = validate_plan(fallback_data)
    except QueryPlanError:
        raise HTTPException(
            status_code=422,
            detail="I could not safely interpret that question. Please rephrase it using supported fields or operations.",
        )

    if plan.operation == "find" and not plan.filter:
        if question_has_unresolved_constraint(normalized_hint or question):
            raise HTTPException(
                status_code=422,
                detail="I could not safely identify one of the conditions in your question. Please clarify the field and value.",
            )
        if question_has_unparsed_filter_clause(normalized_hint or question):
            raise HTTPException(
                status_code=422,
                detail="I could not safely identify the requested filter. Please clarify the field and value.",
            )
        if not fallback_request_is_explicitly_unfiltered(normalized_hint or question):
            raise HTTPException(
                status_code=422,
                detail="I could not safely distinguish a full collection listing from a filtered query. Please clarify the requested records.",
            )
    plan.response_language = detected_language
    return plan


def _apply_fallback_for_omitted_intent(
    question: str,
    normalized_hint: str,
    detected_language: str,
    plan: QueryPlan,
) -> tuple[QueryPlan, bool]:
    """Replace a valid but incomplete LLM plan when fallback recognizes a required join/metric."""
    fallback_question = normalized_hint or question
    collection_name = detect_collection(fallback_question) or detect_collection(question)
    if collection_name is None:
        return plan, False

    fallback_data = generate_rule_fallback_plan(fallback_question, collection_name)
    requested_lookup = fallback_data.get("lookup")
    plan_lookup = plan.lookup.model_dump() if plan.lookup is not None else None
    lookup_is_missing = bool(requested_lookup) and (
        plan.operation != "find"
        or plan.collection != collection_name
        or plan_lookup is None
        or plan_lookup.get("collection") != requested_lookup["collection"]
        or not set(requested_lookup["fields"]).issubset(set(plan_lookup.get("fields") or []))
    )

    distinct_count_is_missing = (
        fallback_data.get("operation") == "group"
        and fallback_data.get("group_operation") == "count_distinct"
        and (
            plan.collection != collection_name
            or plan.operation != "group"
            or plan.group_by != fallback_data.get("group_by")
            or plan.group_operation != "count_distinct"
            or plan.field != fallback_data.get("field")
        )
    )
    if not lookup_is_missing and not distinct_count_is_missing:
        return plan, False

    fallback_filter = fallback_data.get("filter", {})
    if fallback_filter and plan.filter and fallback_filter != plan.filter:
        fallback_data["filter"] = {"$and": [fallback_filter, plan.filter]}
    elif plan.filter:
        fallback_data["filter"] = plan.filter

    try:
        corrected = validate_plan(fallback_data)
    except QueryPlanError as exc:
        logger.info("Semantic fallback rejected because filters could not be preserved: %s", exc)
        raise HTTPException(
            status_code=422,
            detail="I could not safely preserve the requested filters while correcting the query. Please clarify the conditions.",
        ) from exc
    corrected.response_language = detected_language
    logger.info("Using deterministic fallback to preserve an explicit relationship or distinct-count intent.")
    return corrected, True


@app.post("/ask")
def ask_database(
    request: QuestionRequest,
    _: dict = Depends(get_current_user),
) -> dict[str, Any]:
    start_time = time.perf_counter()
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    injection_reason = check_prompt_injection(question)
    if injection_reason:
        raise HTTPException(status_code=422, detail=injection_reason)

    try:
        # 1. Multilingual understanding & semantic RAG search query
        nlu = analyze_question(question, use_llm_hint=False)

        # 2. Semantic Schema Retrieval (ChromaDB top-K + live MongoDB discovery)
        schema_context = retrieve_relevant_schemas(
            question,
            search_query=nlu.semantic_search_query,
            collection_provider=get_collection,
        )

        # 3. LLM-first structured Query Planning (with 1 bounded retry)
        plan_source = "ollama"
        try:
            plan = generate_structured_plan(
                question,
                schema_context=schema_context,
                normalized_hint=nlu.semantic_search_query,
                detected_language=nlu.detected_language,
            )
        except QueryPlanError as exc:
            logger.info("LLM planner fallback triggered: %s", exc)
            plan_source = "rules_fallback"
            plan = _attempt_offline_fallback(
                question,
                nlu.semantic_search_query,
                nlu.detected_language,
            )

        if plan_source == "ollama" and not plan.clarification:
            plan, used_semantic_fallback = _apply_fallback_for_omitted_intent(
                question,
                nlu.semantic_search_query,
                nlu.detected_language,
                plan,
            )
            if used_semantic_fallback:
                plan_source = "rules_fallback"

        # 4. Handle clarifications or unanswerable questions without querying MongoDB
        if plan.clarification:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
            return {
                "status": "clarification",
                "needs_clarification": True,
                "clarification": plan.clarification,
                "question": question,
                "interpreted_question": nlu.semantic_search_query,
                "detected_language": nlu.detected_language,
                "plan_source": plan_source,
                "retrieved_collections": [item["collection"] for item in schema_context],
                "answer_text": plan.clarification,
                "execution_time_ms": elapsed_ms,
            }

        if plan.collection is None:
            raise HTTPException(
                status_code=422,
                detail="I could not identify the relevant database collection. Please clarify your question.",
            )

        collection_name = plan.collection
        mongo_filter = plan.filter

        # Ensure schema context includes the chosen collection (if LLM selected
        # a valid allowlisted collection outside the top-K RAG slice).
        selected_schema_entry = next(
            (item for item in schema_context if item.get("collection") == collection_name),
            None,
        )
        if selected_schema_entry is None:
            selected_schema_entry = CANONICAL_SCHEMAS[collection_name]

        # 5. Execute read-only MongoDB query
        lookup_dict = plan.lookup.model_dump() if plan.lookup is not None else None
        if plan.operation == "find":
            projection_dict: Optional[dict[str, int]] = None
            if plan.projection:
                projection_dict = {field: 1 for field in plan.projection}
                projection_dict["_id"] = 0
            if lookup_dict:
                results, pipeline = _executor_find_query(
                    get_collection,
                    collection_name,
                    mongo_filter,
                    limit=plan.limit,
                    sort=plan.sort or None,
                    projection=projection_dict,
                    offset=plan.offset,
                    lookup=lookup_dict,
                )
            else:
                results = execute_find_query(
                    collection_name,
                    mongo_filter,
                    limit=plan.limit,
                    sort=plan.sort or None,
                    projection=projection_dict,
                    offset=plan.offset,
                )
                pipeline = None
            query_type = "find"
            answer: Any = results
            result_count = len(results)
        else:
            results, pipeline = execute_general_aggregation(
                collection_name,
                plan,
                schema_context,
            )
            query_type = "aggregation"
            answer = results[0] if len(results) == 1 else results
            if plan.operation == "count":
                result_count = results[0].get("count", 0) if results else 0
            else:
                result_count = len(results)

        # 6. Grounded natural-language answer generation in the user's language
        response_lang = plan.response_language or nlu.detected_language
        if plan_source == "rules_fallback":
            answer_text = grounded_fallback_answer(
                question,
                results,
                plan.operation,
                response_language=response_lang,
                explanation=plan.explanation,
            )
            answer_generation_status = "grounded_fallback"
        else:
            answer_text = generate_answer(
                question,
                results,
                collection_name,
                plan.operation,
                response_language=response_lang,
                explanation=plan.explanation,
                total_count=result_count,
            )
            answer_generation_status = "generated"
            if not answer_text:
                answer_text = grounded_fallback_answer(
                    question,
                    results,
                    plan.operation,
                    response_language=response_lang,
                    explanation=plan.explanation,
                )
                answer_generation_status = "grounded_fallback"

        # 7. Persist query history (non-fatal if Mongo user is read-only)
        save_query_history(
            question,
            collection_name,
            query_type,
            mongo_filter,
            result_count,
            plan_source=plan_source,
            detected_language=response_lang,
        )

        generated_query: dict[str, Any] = {
            "collection": collection_name,
            "operation": plan.operation,
            "filter": mongo_filter,
            "sort": plan.sort,
            "projection": plan.projection,
            "limit": plan.limit,
            "offset": plan.offset,
        }
        if plan.having:
            generated_query["having"] = plan.having
        if lookup_dict:
            generated_query["lookup"] = lookup_dict
        if pipeline is not None:
            generated_query["pipeline"] = pipeline

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        return {
            "status": "success",
            "needs_clarification": False,
            "question": question,
            "interpreted_question": nlu.semantic_search_query,
            "detected_language": response_lang,
            "nlu_source": nlu.nlu_source,
            "plan_source": plan_source,
            "retrieved_collections": [item["collection"] for item in schema_context],
            "retrieved_schema": retrieve_schema(question, collection_name, schema_context),
            "selected_schema": selected_schema_entry["fields"],
            "collection": collection_name,
            "query_type": query_type,
            "mongo_filter": mongo_filter,
            "pipeline": pipeline,
            "generated_query": generated_query,
            "validated_plan": plan.model_dump(),
            "explanation": plan.explanation,
            "record_count": result_count,
            "answer": answer,
            "answer_text": answer_text,
            "answer_generation_status": answer_generation_status,
            "results": results,
            "pagination": {
                "enabled": plan.operation in {"find", "group", "distinct"}
                and plan.limit == settings.max_query_limit
                and len(results) >= plan.limit,
                "offset": plan.offset,
                "limit": plan.limit,
                "page": (plan.offset // plan.limit) + 1,
                "has_more": len(results) >= plan.limit,
            },
            "execution_time_ms": elapsed_ms,
        }

    except HTTPException:
        raise
    except PyMongoError:
        logger.exception("MongoDB error while executing query")
        raise HTTPException(
            status_code=503,
            detail="The database could not execute the query right now. Please try again.",
        )
    except Exception:
        logger.exception("Natural-language query failed")
        raise HTTPException(
            status_code=500,
            detail="The query could not be completed due to a server error.",
        )


@app.post("/ask/page")
def fetch_query_page(
    request: QueryPageRequest,
    _: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Fetch another bounded page from a previously validated read-only query plan."""
    plan_data = dict(request.plan)
    original_limit = plan_data.get("limit", settings.max_query_limit)
    if type(original_limit) is not int or request.limit > original_limit:
        raise HTTPException(
            status_code=422,
            detail="The page size cannot exceed the validated query limit.",
        )
    if original_limit < settings.max_query_limit and request.offset >= original_limit:
        raise HTTPException(
            status_code=422,
            detail="The requested query limit has already been reached.",
        )
    plan_data["limit"] = request.limit
    plan_data["offset"] = request.offset
    try:
        plan = validate_plan(plan_data)
    except QueryPlanError as exc:
        raise HTTPException(
            status_code=422,
            detail="The saved query plan is no longer valid. Run the question again.",
        ) from exc

    if plan.collection is None or plan.operation not in {"find", "group", "distinct"}:
        raise HTTPException(
            status_code=422,
            detail="Only find, grouped, and distinct results can be paginated.",
        )

    try:
        if plan.operation == "find":
            projection = None
            if plan.projection:
                projection = {field: 1 for field in plan.projection}
                projection["_id"] = 0
            lookup = plan.lookup.model_dump() if plan.lookup is not None else None
            results = execute_find_query(
                plan.collection,
                plan.filter,
                limit=plan.limit,
                sort=plan.sort or None,
                projection=projection,
                offset=plan.offset,
                lookup=lookup,
            )
        else:
            results, _ = execute_general_aggregation(
                plan.collection,
                plan,
                CANONICAL_SCHEMAS,
            )
    except PyMongoError as exc:
        logger.exception("MongoDB error while fetching a query page")
        raise HTTPException(
            status_code=503,
            detail="The database could not fetch the next page right now. Please try again.",
        ) from exc

    return {
        "results": results,
        "pagination": {
            "enabled": True,
            "offset": plan.offset,
            "limit": plan.limit,
            "page": (plan.offset // plan.limit) + 1,
            "has_more": len(results) >= plan.limit,
        },
    }


@app.get("/ask")
def ask_database_get(
    question: str,
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    return ask_database(QuestionRequest(question=question), user)


# =========================================================
# HISTORY, STATS & STUDENTS ENDPOINTS
# =========================================================

@app.get("/history")
def get_history(
    limit: int = 100,
    _: dict = Depends(get_current_user),
) -> dict[str, Any]:
    safe_limit = min(max(limit, 1), 500)
    try:
        records = list(
            history_collection.find({}, {"_id": 0})
            .sort("created_at", DESCENDING)
            .limit(safe_limit)
        )
        return {"history": records}
    except PyMongoError:
        logger.exception("Failed to read query history")
        raise HTTPException(status_code=503, detail="Database is unavailable.")


@app.delete("/history")
def clear_history(_: dict = Depends(get_current_user)) -> dict[str, str]:
    try:
        history_collection.delete_many({})
        return {"message": "Query history cleared"}
    except PyMongoError:
        logger.exception("Failed to clear query history")
        raise HTTPException(status_code=503, detail="Database is unavailable.")


@app.get("/stats")
def get_statistics(_: dict = Depends(get_current_user)) -> dict[str, int]:
    try:
        return {
            "students": students_collection.count_documents({}),
            "teachers": teachers_collection.count_documents({}),
            "courses": courses_collection.count_documents({}),
            "attendance": attendance_collection.count_documents({}),
            "fees": fees_collection.count_documents({}),
            "exams": exams_collection.count_documents({}),
            "query_history": history_collection.count_documents({}),
        }
    except PyMongoError:
        logger.exception("Failed to compute database statistics")
        raise HTTPException(status_code=503, detail="Database is unavailable.")


@app.get("/students")
def get_students(
    limit: int = 100,
    _: dict = Depends(get_current_user),
) -> dict[str, Any]:
    safe_limit = min(max(limit, 1), settings.max_query_limit)
    try:
        results = list(
            students_collection.find({}, {"_id": 0, "seed_source": 0}).limit(safe_limit)
        )
        return {"count": len(results), "students": results}
    except PyMongoError:
        logger.exception("Failed to retrieve students")
        raise HTTPException(status_code=503, detail="Database is unavailable.")
