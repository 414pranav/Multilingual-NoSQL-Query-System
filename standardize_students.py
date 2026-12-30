import os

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


# ============================================================
# YEAR CONVERSION FUNCTION
# ============================================================

def convert_year(year):
    """
    Convert different year formats into numbers.

    First Year  -> 1
    Second Year -> 2
    Third Year  -> 3
    Final Year  -> 4
    """

    if isinstance(year, int):
        return year

    if isinstance(year, str):

        year_lower = year.strip().lower()

        if "first" in year_lower:
            return 1

        if "second" in year_lower:
            return 2

        if "third" in year_lower:
            return 3

        if "final" in year_lower or "fourth" in year_lower:
            return 4

        # Try converting strings like "1", "2", "3", "4"
        try:
            number = int(year_lower)

            if number in [1, 2, 3, 4]:
                return number

        except ValueError:
            pass

    return None


# ============================================================
# FIND GENERATED STUDENTS
# ============================================================

generated_students = list(
    students_collection.find(
        {
            "seed_source": "seed_data_v3"
        }
    )
)

print("========================================")
print("STUDENT STANDARDIZATION")
print("========================================")

print(
    f"Generated students found: {len(generated_students)}"
)


# ============================================================
# CHECK IF GENERATED STUDENTS EXIST
# ============================================================

if len(generated_students) == 0:

    print("\nNo seed_data_v3 students found.")

    print(
        "Your generated student data may already be standardized."
    )

    client.close()
    exit()


# ============================================================
# CONVERT GENERATED STUDENTS
# ============================================================

updated_count = 0
skipped_count = 0

for student in generated_students:

    # --------------------------------------------------------
    # GET EXISTING ROLL NUMBER
    # --------------------------------------------------------

    roll_no = student.get("roll_no")

    if roll_no is None:

        print(
            f"Skipping document {student.get('_id')} "
            f"because roll_no is missing."
        )

        skipped_count += 1
        continue


    # --------------------------------------------------------
    # CREATE STANDARD STUDENT ID
    # --------------------------------------------------------

    # We keep the generated roll number as the student ID.
    student_id = roll_no


    # --------------------------------------------------------
    # CONVERT YEAR
    # --------------------------------------------------------

    old_year = student.get("year")

    new_year = convert_year(old_year)

    if new_year is None:

        print(
            f"Skipping student {roll_no}: "
            f"unknown year format = {old_year}"
        )

        skipped_count += 1
        continue


    # --------------------------------------------------------
    # UPDATE DOCUMENT
    # --------------------------------------------------------

    update_data = {

        "student_id": student_id,

        "name": student.get(
            "name",
            "Unknown"
        ),

        "department": student.get(
            "department",
            "CSE"
        ),

        "year": new_year,

        "city": student.get(
            "city",
            "Unknown"
        ),

        "cgpa": student.get(
            "cgpa",
            0
        )
    }


    # --------------------------------------------------------
    # REMOVE OLD roll_no FIELD
    # --------------------------------------------------------

    students_collection.update_one(

        {
            "_id": student["_id"]
        },

        {
            "$set": update_data,

            "$unset": {
                "roll_no": ""
            }
        }
    )

    updated_count += 1


# ============================================================
# CREATE INDEX
# ============================================================

students_collection.create_index(
    "student_id"
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n========================================")
print("STANDARDIZATION COMPLETED")
print("========================================")

print(
    f"Students updated: {updated_count}"
)

print(
    f"Students skipped: {skipped_count}"
)

print(
    f"Total students in collection: "
    f"{students_collection.count_documents({})}"
)

print("========================================")


# ============================================================
# DISPLAY SAMPLE STUDENTS
# ============================================================

print("\nSample standardized student records:\n")

sample_students = students_collection.find(
    {},
    {
        "_id": 0
    }
).limit(7)

for student in sample_students:

    print(student)


# ============================================================
# CLOSE DATABASE CONNECTION
# ============================================================

client.close()

print("\nMongoDB connection closed.")
print("Done.")