"""Canonical database schemas, allowlists, verified relationships, and notes.

This module is the single source of truth for the allowed MongoDB collections,
internal excluded fields, field descriptions/types, and verified relationships
between collections.
"""

from typing import Any


INTERNAL_FIELDS: frozenset[str] = frozenset({"_id", "seed_source"})

ALLOWED_COLLECTIONS: tuple[str, ...] = (
    "students",
    "teachers",
    "courses",
    "attendance",
    "fees",
    "exams",
)

# Fields whose low-cardinality distinct values help the LLM generate accurate
# case-sensitive equality filters without guessing spellings.
CATEGORICAL_FIELDS: dict[str, tuple[str, ...]] = {
    "students": ("department", "year", "city"),
    "teachers": ("department", "subject"),
    "courses": ("department", "credits", "semester"),
    "attendance": ("subject", "status"),
    "fees": ("payment_status",),
    "exams": ("department", "year", "exam_type", "result"),
}

schemas: dict[str, dict[str, Any]] = {
    "students": {
        "collection": "students",
        "description": "Stores student academic and personal details including ID, name, department, year, city, and CGPA.",
        "keywords": "student students pupil learner admission college city mumbai pune kolhapur cgpa gpa department year विद्यार्थी छात्र",
        "notes": "Each document represents one student. year is an integer (1-4). Joinable to attendance.roll_no, fees.roll_no, and exams.student_id via student_id.",
        "fields": {
            "student_id": {"description": "Unique numeric student identifier (matches attendance.roll_no, fees.roll_no, exams.student_id)", "type": "number"},
            "name": {"description": "Student's full name", "type": "string"},
            "department": {"description": "Academic department code (e.g., CSE, IT, AIML, ENTC, ECE, Mechanical, Civil)", "type": "string"},
            "year": {"description": "Academic year as integer (1, 2, 3, or 4)", "type": "number"},
            "city": {"description": "Student's home city", "type": "string"},
            "cgpa": {"description": "Student's cumulative GPA (float)", "type": "number"},
        },
        "numeric_fields": ["student_id", "year", "cgpa"],
    },
    "teachers": {
        "collection": "teachers",
        "description": "Stores faculty/teacher details including ID, name, single primary subject taught, department, and years of experience.",
        "keywords": "teacher teachers faculty professor lecturer experience subject department शिक्षक प्राध्यापक अध्यापक",
        "notes": "Each teacher stores one subject only. courses has NO teacher_id field, so courses-per-teacher cannot be counted.",
        "fields": {
            "teacher_id": {"description": "Unique teacher ID string (e.g., T101, T1001)", "type": "string"},
            "name": {"description": "Teacher's full name", "type": "string"},
            "subject": {"description": "Single subject taught by the teacher", "type": "string"},
            "department": {"description": "Teacher's department code", "type": "string"},
            "experience": {"description": "Years of teaching experience (integer)", "type": "number"},
        },
        "numeric_fields": ["experience"],
    },
    "courses": {
        "collection": "courses",
        "description": "Stores catalog information for courses/subjects offered by departments, including credits and semester.",
        "keywords": "course courses subject subjects credits semester curriculum department अभ्यासक्रम पाठ्यक्रम विषय",
        "notes": "Catalog only: NO teacher_id and NO enrollment field. Use exams grouped by course_name for exam-based enrollment.",
        "fields": {
            "course_id": {"description": "Unique course ID string (e.g., C101, C1001)", "type": "string"},
            "course_name": {"description": "Name of the course (matches exams.course_name)", "type": "string"},
            "department": {"description": "Department offering the course", "type": "string"},
            "credits": {"description": "Course credit value (integer, e.g., 2, 3, 4)", "type": "number"},
            "semester": {"description": "Semester number (integer, 1-8)", "type": "number"},
        },
        "numeric_fields": ["credits", "semester"],
    },
    "attendance": {
        "collection": "attendance",
        "description": "Stores individual daily attendance session records per student roll number and subject (Present/Absent).",
        "keywords": "attendance attend absent present percentage rate subject date roll_no उपस्थिती उपस्थिति हजेरी हाजिरी अनुपस्थित",
        "notes": "Session rows only (NO percentage field). For attendance %, group by roll_no or subject using percentage_where with field='status', condition_value='Present'.",
        "fields": {
            "roll_no": {"description": "Student roll number (matches students.student_id)", "type": "number"},
            "subject": {"description": "Subject/course name for the session", "type": "string"},
            "date": {"description": "Attendance date string (YYYY-MM-DD)", "type": "string"},
            "status": {"description": "Attendance status: 'Present' or 'Absent'", "type": "string"},
        },
        "numeric_fields": ["roll_no"],
    },
    "fees": {
        "collection": "fees",
        "description": "Stores student fee payment records including fee amount, payment status (Paid/Pending), and payment date.",
        "keywords": "fee fees payment paid unpaid pending due collected amount revenue शुल्क फी फीस थकबाकी भुगतान",
        "notes": "Collected fees: filter payment_status='Paid', sum amount. Unpaid/pending fees: filter payment_status='Pending' ONLY (do NOT filter on payment_date).",
        "fields": {
            "roll_no": {"description": "Student roll number (matches students.student_id)", "type": "number"},
            "student_name": {"description": "Student's name", "type": "string"},
            "amount": {"description": "Fee amount (number)", "type": "number"},
            "payment_status": {"description": "Payment status: 'Paid' or 'Pending'", "type": "string"},
            "payment_date": {"description": "Payment date string (YYYY-MM-DD) or null if unpaid", "type": "mixed"},
        },
        "numeric_fields": ["roll_no", "amount"],
    },
    "exams": {
        "collection": "exams",
        "description": "Stores student examination marks, grades/results (Pass/Fail), exam type, course participation, and department/year snapshots.",
        "keywords": "exam exams examination marks score grade result pass fail enrollment course_name midterm internal end semester परीक्षा गुण अंक निकाल परिणाम",
        "notes": "No separate enrollments collection; exams links student_id and course_name. Prefer course_name over course_code.",
        "fields": {
            "exam_id": {"description": "Unique numeric exam record ID", "type": "number"},
            "student_id": {"description": "Student ID (matches students.student_id)", "type": "number"},
            "student_name": {"description": "Student's name", "type": "string"},
            "department": {"description": "Student's department code", "type": "string"},
            "year": {"description": "Student's academic year (1-4)", "type": "number"},
            "course_code": {"description": "Course code string", "type": "string"},
            "course_name": {"description": "Name of the course (matches courses.course_name)", "type": "string"},
            "exam_type": {"description": "Type of exam: 'Midterm', 'Internal', or 'End Semester'", "type": "string"},
            "marks": {"description": "Marks obtained by the student (number)", "type": "number"},
            "max_marks": {"description": "Maximum possible marks (number)", "type": "number"},
            "result": {"description": "Exam result: 'Pass' or 'Fail'", "type": "string"},
        },
        "numeric_fields": ["exam_id", "student_id", "year", "marks", "max_marks"],
    },
}

relationships: list[dict[str, Any]] = [
    {
        "from": {"collection": "attendance", "field": "roll_no"},
        "to": {"collection": "students", "field": "student_id"},
        "cardinality": "many-to-one",
        "description": "Each attendance session belongs to one student (attendance.roll_no = students.student_id).",
    },
    {
        "from": {"collection": "fees", "field": "roll_no"},
        "to": {"collection": "students", "field": "student_id"},
        "cardinality": "many-to-one",
        "description": "Each fee record belongs to one student (fees.roll_no = students.student_id).",
    },
    {
        "from": {"collection": "exams", "field": "student_id"},
        "to": {"collection": "students", "field": "student_id"},
        "cardinality": "many-to-one",
        "description": "Each exam record belongs to one student (exams.student_id = students.student_id).",
    },
    {
        "from": {"collection": "exams", "field": "course_name"},
        "to": {"collection": "courses", "field": "course_name"},
        "cardinality": "many-to-one",
        "description": "Each exam record references a course by course_name.",
    },
    {
        "from": {"collection": "teachers", "field": "subject"},
        "to": {"collection": "attendance", "field": "subject"},
        "cardinality": "many-to-many",
        "description": "Teachers teach a subject that matches attendance.subject.",
    },
]


def is_verified_relationship(
    from_collection: str,
    local_field: str,
    to_collection: str,
    foreign_field: str,
) -> bool:
    """Return True if (from_collection.local_field -> to_collection.foreign_field) is verified."""
    for rel in relationships:
        src = rel["from"]
        dst = rel["to"]
        if (
            src["collection"] == from_collection
            and src["field"] == local_field
            and dst["collection"] == to_collection
            and dst["field"] == foreign_field
        ):
            return True
        if (
            dst["collection"] == from_collection
            and dst["field"] == local_field
            and src["collection"] == to_collection
            and src["field"] == foreign_field
        ):
            return True
    return False


def relationships_for_collections(collection_names: set[str]) -> list[dict[str, Any]]:
    """Return relationships touching at least one of the specified collections."""
    return [
        rel
        for rel in relationships
        if rel["from"]["collection"] in collection_names
        or rel["to"]["collection"] in collection_names
    ]
