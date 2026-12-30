import os
import random

from dotenv import load_dotenv
from pymongo import MongoClient


load_dotenv()

# ============================================================
# MONGODB CONNECTION
# ============================================================

client = MongoClient(
    os.getenv("MONGO_URL", "mongodb://localhost:27017/"),
    serverSelectionTimeoutMS=int(os.getenv("MONGO_TIMEOUT_MS", "5000")),
)
db = client[os.getenv("DATABASE_NAME", "college_db")]

students_collection = db["students"]
courses_collection = db["courses"]
exams_collection = db["exams"]


# ============================================================
# SEED MARKER
# ============================================================

SEED_MARKER = "seed_exams_v2"


# ============================================================
# REMOVE OLD EXAM DATA CREATED BY THIS SCRIPT
# ============================================================

deleted = exams_collection.delete_many({
    "seed_source": {
        "$in": [
            "seed_exams_v1",
            "seed_exams_v2"
        ]
    }
})

print("========================================")
print("EXAM DATA GENERATION")
print("========================================")

print(
    f"Removed old generated exam records: "
    f"{deleted.deleted_count}"
)


# ============================================================
# GET STANDARDIZED STUDENTS
# ============================================================

students = list(
    students_collection.find(
        {
            "student_id": {
                "$exists": True
            }
        },
        {
            "_id": 0,
            "student_id": 1,
            "name": 1,
            "department": 1,
            "year": 1
        }
    )
)

print(
    f"Students available: {len(students)}"
)


# ============================================================
# GET COURSES
# ============================================================

courses = list(
    courses_collection.find(
        {},
        {
            "_id": 0,
            "course_id": 1,
            "course_code": 1,
            "course_name": 1
        }
    )
)

print(
    f"Courses available: {len(courses)}"
)


# ============================================================
# VALIDATE DATA
# ============================================================

if len(students) == 0:

    print("\nERROR: No students found.")
    print("Make sure the students collection contains student_id.")

    client.close()
    exit()


if len(courses) == 0:

    print("\nERROR: No courses found.")

    client.close()
    exit()


# ============================================================
# EXAM OPTIONS
# ============================================================

exam_types = [
    "Midterm",
    "Internal",
    "End Semester"
]


# ============================================================
# GENERATE EXAMS
# ============================================================

exam_records = []

exam_id = 1


for student in students:

    student_id = student.get("student_id")

    name = student.get(
        "name",
        "Unknown"
    )

    department = student.get(
        "department",
        "CSE"
    )

    year = student.get(
        "year",
        1
    )


    # --------------------------------------------------------
    # SELECT 5 COURSES
    # --------------------------------------------------------

    number_of_courses = min(
        5,
        len(courses)
    )

    selected_courses = random.sample(
        courses,
        number_of_courses
    )


    # --------------------------------------------------------
    # CREATE EXAM RECORDS
    # --------------------------------------------------------

    for course in selected_courses:

        course_code = course.get(
            "course_code",
            course.get("course_id", "CS101")
        )

        course_name = course.get(
            "course_name",
            "Computer Science"
        )


        # Generate marks
        marks = random.randint(
            35,
            100
        )


        # Determine result
        if marks >= 40:
            result = "Pass"
        else:
            result = "Fail"


        # Create document
        exam_record = {

            "exam_id": exam_id,

            "student_id": student_id,

            "student_name": name,

            "department": department,

            "year": year,

            "course_code": course_code,

            "course_name": course_name,

            "exam_type": random.choice(
                exam_types
            ),

            "marks": marks,

            "max_marks": 100,

            "result": result,

            "seed_source": SEED_MARKER
        }


        exam_records.append(
            exam_record
        )

        exam_id += 1


# ============================================================
# INSERT DATA
# ============================================================

if len(exam_records) > 0:

    exams_collection.insert_many(
        exam_records
    )

    print(
        f"Inserted exam records: "
        f"{len(exam_records)}"
    )

else:

    print(
        "No exam records were generated."
    )


# ============================================================
# CREATE INDEXES
# ============================================================

exams_collection.create_index(
    "exam_id"
)

exams_collection.create_index(
    "student_id"
)

exams_collection.create_index(
    "department"
)

exams_collection.create_index(
    "year"
)

exams_collection.create_index(
    "course_code"
)

exams_collection.create_index(
    "marks"
)

exams_collection.create_index(
    "result"
)


# ============================================================
# FINAL COUNT
# ============================================================

total_exams = exams_collection.count_documents({})


print("\n========================================")
print("EXAMS COLLECTION CREATED SUCCESSFULLY")
print("========================================")

print(
    f"Total exam records: {total_exams}"
)

print(
    f"Students used: {len(students)}"
)

print(
    f"Courses available: {len(courses)}"
)

print(
    "Exam records per student: up to 5"
)

print("========================================")


# ============================================================
# SHOW SAMPLE DATA
# ============================================================

print("\nSample exam records:\n")


sample_records = exams_collection.find(
    {
        "seed_source": SEED_MARKER
    },
    {
        "_id": 0
    }
).limit(5)


for record in sample_records:

    print(record)


# ============================================================
# CLOSE CONNECTION
# ============================================================

client.close()

print("\nMongoDB connection closed.")
print("Done.")