"""Comprehensive tests for QueryPlan validation, pipeline security, RAG, and LLM planning."""

import pytest

from backend import query_planner, schema_retrieval
from backend.language_understanding import analyze_question, detect_language
from backend.query_executor import build_aggregation_pipeline
from backend.query_validator import QueryPlanError, validate_pipeline, validate_plan


@pytest.mark.parametrize(
    "collection,field",
    [
        ("students", "cgpa"),
        ("teachers", "experience"),
        ("courses", "credits"),
        ("attendance", "status"),
        ("fees", "amount"),
        ("exams", "marks"),
    ],
)
def test_valid_find_plans_for_all_collections(collection, field):
    plan = validate_plan({
        "collection": collection,
        "operation": "find",
        "filter": {field: "Present"} if field == "status" else {},
        "sort": {},
        "projection": [field],
        "limit": 20,
    })
    assert plan.collection == collection


def test_nested_and_or_filter_accepted():
    plan = validate_plan({
        "collection": "students",
        "operation": "find",
        "filter": {
            "$and": [
                {"department": {"$eq": "CSE"}},
                {"$or": [{"year": {"$gte": 2}}, {"cgpa": {"$gt": 8.0}}]},
            ]
        },
        "limit": 10,
    })
    assert plan.filter["$and"]


@pytest.mark.parametrize(
    "bad_filter",
    [
        {"unknown_field": "x"},
        {"seed_source": "seed_data_v3"},
        {"$where": "return true"},
        {"department": {"$function": "evil"}},
        {"status": "$ne"},
        {"cgpa": {"$regex": "8.*"}},
        {"$and": [{"$gt": 1}]},
        {"year": {"$in": []}},
        {"$or": [{"department": "CSE"}] * 11},
        {"city": {"$regex": "(a+)+$"}},
    ],
)
def test_unsafe_filters_rejected(bad_filter):
    with pytest.raises(QueryPlanError):
        validate_plan({
            "collection": "students",
            "operation": "find",
            "filter": bad_filter,
            "limit": 10,
        })


def test_categorical_value_case_canonicalization():
    live_schema = [{
        "collection": "students",
        "fields": {
            "city": {"type": "string", "values": ["Mumbai", "Pune", "Kolhapur"]},
            "department": {"type": "string", "values": ["CSE", "IT"]},
        },
        "categorical_values": {"city": ["Mumbai", "Pune", "Kolhapur"], "department": ["CSE", "IT"]},
        "numeric_fields": [],
    }]
    plan = validate_plan({
        "collection": "students",
        "operation": "find",
        "filter": {"city": "mumbai", "department": "computer science and engineering"},
    }, schema_context=live_schema)
    assert plan.filter == {"city": "Mumbai", "department": "CSE"}


def test_percentage_where_having_and_verified_lookup_pipeline():
    plan = validate_plan({
        "collection": "attendance",
        "operation": "group",
        "group_by": "roll_no",
        "group_operation": "percentage_where",
        "field": "status",
        "condition_value": "present",
        "having": {"percentage": {"$lt": 75}},
        "lookup": {
            "collection": "students",
            "local_field": "roll_no",
            "foreign_field": "student_id",
            "as_field": "student",
            "fields": ["name", "department", "year"],
        },
        "sort": {"percentage": 1},
        "limit": 25,
    })
    assert plan.condition_value == "Present"
    pipeline = build_aggregation_pipeline("attendance", plan)
    assert any("$lookup" in stage for stage in pipeline)
    assert any("$match" in stage and "percentage" in stage["$match"] for stage in pipeline)
    validate_pipeline(pipeline)


def test_unverified_lookup_and_dangerous_pipeline_stages_rejected():
    with pytest.raises(QueryPlanError, match="not verified"):
        validate_plan({
            "collection": "teachers",
            "operation": "find",
            "lookup": {
                "collection": "courses",
                "local_field": "teacher_id",
                "foreign_field": "course_id",
                "as_field": "course",
            },
        })

    for bad_pipeline in (
        [{"$out": "hacked"}],
        [{"$merge": {"into": "hacked"}}],
        [{"$lookup": {"from": "secrets", "localField": "a", "foreignField": "b", "as": "x"}}],
        [{"$lookup": {"from": "students", "pipeline": [], "as": "x"}}],
        [{"$match": {"$where": "true"}}],
    ):
        with pytest.raises(QueryPlanError):
            validate_pipeline(bad_pipeline)


def test_count_distinct_enrollment_proxy_pipeline():
    plan = validate_plan({
        "collection": "exams",
        "operation": "group",
        "group_by": "course_name",
        "group_operation": "count_distinct",
        "field": "student_id",
        "sort": {"count_distinct_student_id": -1},
        "limit": 5,
        "explanation": "Derived from exams records because no separate enrollments collection exists.",
    })
    pipeline = build_aggregation_pipeline("exams", plan)
    assert any("$addFields" in stage for stage in pipeline)
    assert any(stage == {"$sort": {"count_distinct_student_id": -1}} for stage in pipeline)


def test_projection_sort_and_limit_validated():
    plan = validate_plan({
        "collection": "students",
        "operation": "find",
        "sort": {"cgpa": -1, "year": 1},
        "projection": ["name", "cgpa"],
        "limit": 15,
    })
    assert plan.sort == {"cgpa": -1, "year": 1}

    model_proj = validate_plan({
        "collection": "students",
        "operation": "find",
        "projection": {"_id": 0, "student_id": 1, "cgpa": 1},
    })
    assert model_proj.projection == ["student_id", "cgpa"]

    for bad in (
        {"collection": "students", "operation": "find", "sort": {"password": 1}},
        {"collection": "students", "operation": "find", "projection": ["password"]},
        {"collection": "students", "operation": "find", "projection": {"name": 0}},
        {"collection": "students", "operation": "find", "limit": 101},
        {"collection": "secret", "operation": "find"},
    ):
        with pytest.raises(QueryPlanError):
            validate_plan(bad)


def test_invalid_plan_retried_with_validation_feedback(monkeypatch):
    prompts = []
    responses = [
        '{"collection":"students","operation":"avg","filter":{},"sort":{},"projection":null,"group_by":null,"field":"secret","group_operation":"count","limit":100,"offset":0,"clarification":null}',
        '{"collection":"students","operation":"avg","filter":{},"sort":{},"projection":null,"group_by":null,"field":"cgpa","group_operation":"count","limit":100,"offset":0,"clarification":null}',
    ]

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": self.value}

    def fake_post(url, **kwargs):
        prompts.append(kwargs["json"]["prompt"])
        return Response(responses.pop(0))

    monkeypatch.setattr(query_planner.requests, "post", fake_post)
    plan = query_planner.generate_structured_plan("What is the average student CGPA?")
    assert plan.field == "cgpa"
    assert len(prompts) == 2
    assert "rejected" in prompts[1]


def test_rag_prompt_only_includes_retrieved_collections(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": '{"collection":"fees","operation":"sum","filter":{"payment_status":"Paid"},"field":"amount","limit":100,"offset":0}'
            }

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(query_planner.requests, "post", fake_post)
    rag_slice = [{
        "collection": "fees",
        "description": "Fees",
        "fields": {
            "amount": {"type": "number", "description": "Amount"},
            "payment_status": {"type": "string", "values": ["Paid", "Pending"]},
        },
        "numeric_fields": ["amount"],
        "categorical_values": {"payment_status": ["Paid", "Pending"]},
    }]
    plan = query_planner.generate_structured_plan("Total fee collected?", schema_context=rag_slice)
    prompt = captured["json"]["prompt"]
    assert plan.collection == "fees"
    assert '"fees"' in prompt
    assert '"other_collections"' in prompt
    assert captured["timeout"] == query_planner.settings.ollama_request_timeout_seconds
    assert captured["json"]["options"]["num_predict"] == 192
    # Teachers full schema should NOT be dumped when RAG retrieved only fees.
    assert '"experience"' not in prompt


def test_answer_generation_has_short_timeout_and_output_limit(monkeypatch):
    from backend import response_generator

    captured = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "There are 2 matching students."}

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(response_generator.requests, "post", fake_post)
    answer = response_generator.generate_answer(
        "How many students?",
        [{"count": 2}],
        "students",
        "count",
    )

    assert answer == "There are 2 matching students."
    assert captured["timeout"] <= 12
    assert captured["json"]["options"]["num_predict"] == 128


def test_live_schema_discovery_excludes_internal_and_captures_values(monkeypatch):
    class Cursor:
        def __init__(self, rows):
            self.rows = rows

        def limit(self, count):
            self.rows = self.rows[:count]
            return self

        def max_time_ms(self, ms):
            return self

        def __iter__(self):
            return iter(self.rows)

    class Collection:
        def find(self, query, projection):
            return Cursor([
                {"student_id": 1, "city": "Mumbai", "cgpa": 8.7, "seed_source": "seed_data_v3", "_id": "x"},
                {"student_id": 2, "city": "Pune", "cgpa": 7.5, "seed_source": "seed_data_v3", "_id": "y"},
            ])

        def distinct(self, field):
            return ["Mumbai", "Pune"] if field == "city" else []

    schema_retrieval.reset_caches()
    monkeypatch.setattr(schema_retrieval, "chromadb", None)
    discovered = schema_retrieval.retrieve_relevant_schemas(
        "students city",
        collection_provider=lambda name: Collection(),
    )
    student_schema = next(item for item in discovered if item["collection"] == "students")
    assert "seed_source" not in student_schema["fields"]
    assert "cgpa" in student_schema["numeric_fields"]
    assert student_schema["categorical_values"]["city"] == ["Mumbai", "Pune"]


@pytest.mark.parametrize("text,expected", [
    ("Show all students from Mumbai", "en"),
    ("मला मुंबईमधील सर्व विद्यार्थ्यांची माहिती दाखवा", "mr"),
    ("कितने छात्र मुंबई से हैं?", "hi"),
    ("Show students jinki fees pending hai", "hinglish"),
    ("मला CSE students ची माहिती दाखवा", "mr-en"),
    ("मुझे CSE students की list दिखाओ", "hi-en"),
])
def test_multilingual_language_detection(text, expected):
    assert detect_language(text) == expected


def test_analyze_question_skips_llm_for_english_and_falls_back_for_devanagari(monkeypatch):
    monkeypatch.setattr(
        "backend.language_understanding.llm_semantic_hint",
        lambda q: (_ for _ in ()).throw(AssertionError("should not call LLM for English")),
    )
    en = analyze_question("Show all students from Mumbai", use_llm_hint=True)
    assert en.detected_language == "en"
    assert en.nlu_source == "heuristic"

    monkeypatch.setattr("backend.language_understanding.llm_semantic_hint", lambda q: None)
    mr = analyze_question("मला मुंबईमधील सर्व विद्यार्थ्यांची माहिती दाखवा", use_llm_hint=True)
    assert mr.detected_language == "mr"
    assert "Mumbai" in mr.semantic_search_query or "mumbai" in mr.semantic_search_query.lower()


@pytest.mark.parametrize("question,expected", [
    ("Show all students", "1 matching record(s) found"),
    ("सभी छात्रों की जानकारी दिखाओ", "1 मिलते-जुलते रिकॉर्ड मिले"),
    ("सर्व विद्यार्थ्यांची माहिती दाखवा", "1 जुळणारे रेकॉर्ड मिळाले"),
])
def test_grounded_answer_fallback_localized(question, expected):
    answer = query_planner.grounded_fallback_answer(question, [{"student_id": 1}], "find")
    assert expected in answer


def test_scalar_fallback_answer_uses_exact_db_value():
    assert query_planner.grounded_fallback_answer("How many students?", [{"count": 1005}], "count") == "Total matching records: 1005."
    assert "31,698,887" in query_planner.grounded_fallback_answer("Total fee collected?", [{"sum_amount": 31698887}], "sum")


def test_group_fallback_answer_reports_actual_group_metrics():
    answer = query_planner.grounded_fallback_answer(
        "Which courses have the most distinct students?",
        [
            {"_id": "Data Science", "count_distinct_student_id": 199},
            {"_id": "Python Programming", "count_distinct_student_id": 192},
        ],
        "group",
    )
    assert answer == "Grouped results: Data Science: 199; Python Programming: 192."


def test_serialize_value_preserves_group_key_id_and_strips_seed_source():
    from bson import ObjectId
    from backend.query_executor import serialize_value

    grouped = serialize_value({"_id": "Data Science", "count": 210, "seed_source": "seed_exams_v2"})
    assert grouped == {"_id": "Data Science", "count": 210}

    with_oid = serialize_value({"_id": ObjectId("507f1f77bcf86cd799439011"), "percentage": 74.5678})
    assert with_oid == {"_id": "507f1f77bcf86cd799439011", "percentage": 74.57}


def test_explain_filter_error_gives_actionable_feedback():
    from backend.query_validator import explain_filter_error

    err = explain_filter_error("students", {"payment_status": "Pending"})
    assert err is not None
    assert "payment_status" in err
    assert "students" in err
    assert "city" in err
    assert "fees" in err


def test_find_with_group_by_promotes_to_group_operation():
    plan = validate_plan({
        "collection": "attendance",
        "operation": "find",
        "group_by": "roll_no",
        "group_operation": "percentage_where",
        "field": "status",
        "condition_value": "Present",
        "having": {"percentage": {"$lt": 75}},
    })
    assert plan.operation == "group"
    assert plan.group_by == "roll_no"
    assert plan.having == {"percentage": {"$lt": 75}}

