"""Unit tests for offline fallback engine and frontend helpers."""

from backend import main


def test_collection_detection_for_all_supported_collections():
    cases = {
        "Show all CSE students": "students",
        "सर्व CSE विद्यार्थ्यांची माहिती दाखवा": "students",
        "सभी CSE छात्रों की जानकारी दिखाओ": "students",
        "Show all teachers": "teachers",
        "Show all courses": "courses",
        "Show attendance": "attendance",
        "Count attendance records marked absent": "attendance",
        "Show pending fees": "fees",
        "Show exam marks": "exams",
    }
    for question, expected in cases.items():
        assert main.detect_collection(main.normalize_multilingual_question(question)) == expected
    assert main.detect_collection("Tell me about this") is None


def test_language_digit_normalization():
    normalized = main.normalize_multilingual_question("८० गुण")
    assert "80" in normalized
    assert "marks" in normalized


def test_fallback_requires_explicit_unfiltered_collection_request():
    assert main.fallback_request_is_explicitly_unfiltered("Show all students")
    assert main.fallback_request_is_explicitly_unfiltered("List courses")
    assert not main.fallback_request_is_explicitly_unfiltered("Show students studying robotics")


def test_filter_generation_for_department_year_city_and_cgpa():
    result = main.generate_filter("Show all CSE students", "students")
    assert result == {"department": "CSE"}

    result = main.generate_filter("Show fourth year CSE students from Mumbai with cgpa above 8", "students")
    assert result == {"department": "CSE", "year": 4, "city": "Mumbai", "cgpa": {"$gt": 8.0}}

    fees_filter = main.generate_filter("Show students with pending fees", "fees")
    assert fees_filter == {"payment_status": "Pending"}

    att_filter = main.generate_filter("Show absent attendance for roll 101", "attendance")
    assert att_filter == {"status": "Absent", "roll_no": 101}


def test_query_validation_accepts_safe_fields_and_rejects_dangerous():
    assert main.validate_filter("students", {"department": "CSE"})
    assert main.validate_filter("students", {"$and": [{"department": "CSE"}, {"year": {"$gte": 2}}]})
    assert not main.validate_filter("students", {"$where": "sleep(1000)"})
    assert not main.validate_filter("students", {"password": "admin"})
    assert not main.validate_filter("students", {"seed_source": "seed_data_v3"})
    assert not main.validate_filter("students", {"department": {"$where": "this.department"}})


def test_rule_fallback_supports_limits_sorting_and_aggregation():
    limit_plan = main.generate_rule_fallback_plan("Show top 5 CSE students", "students")
    assert limit_plan["limit"] == 5

    sort_plan = main.generate_rule_fallback_plan("Show lowest CGPA students", "students")
    assert sort_plan["sort"] == {"cgpa": 1}

    count_plan = main.generate_rule_fallback_plan("How many CSE students are there?", "students")
    assert count_plan["operation"] == "count"

    avg_plan = main.generate_rule_fallback_plan("Average CGPA of CSE students", "students")
    assert avg_plan["operation"] == "avg"
    assert avg_plan["field"] == "cgpa"

    collected_plan = main.generate_rule_fallback_plan("Total fee collected from students", "fees")
    assert collected_plan["operation"] == "sum"
    assert collected_plan["field"] == "amount"
    assert collected_plan["filter"]["payment_status"] == "Paid"


def test_all_student_count_variants_are_detected():
    variants = [
        "count of all students",
        "count all students",
        "student count",
        "all students count",
        "total count of students",
        "give me the count of students",
    ]
    for question in variants:
        normalized = main.normalize_multilingual_question(question)
        assert main.detect_collection(normalized) == "students"
        assert main.detect_query_type(normalized) == "aggregation"
