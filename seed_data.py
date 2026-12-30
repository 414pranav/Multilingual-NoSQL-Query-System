import os
import random
from datetime import datetime, timedelta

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


# ============================================================
# SETTINGS
# ============================================================

NUMBER_OF_STUDENTS = 1000
NUMBER_OF_TEACHERS = 100
NUMBER_OF_COURSES = 50

ATTENDANCE_PER_STUDENT = 10

GENERATED_MARKER = "seed_data_v3"


random.seed(42)


# ============================================================
# DATA
# ============================================================

first_names = [
    "Aarav",
    "Aditya",
    "Akash",
    "Amit",
    "Aniket",
    "Arjun",
    "Aryan",
    "Atharva",
    "Dev",
    "Dhruv",
    "Karan",
    "Rahul",
    "Rohan",
    "Rohit",
    "Sahil",
    "Sameer",
    "Sanket",
    "Shubham",
    "Tanmay",
    "Vedant",
    "Vikas",
    "Vivek",
    "Yash",
    "Pranav",
    "Om"
]


last_names = [
    "Patil",
    "Pawar",
    "Shinde",
    "Jadhav",
    "Deshmukh",
    "Kulkarni",
    "Joshi",
    "Kadam",
    "More",
    "Chavan",
    "Gaikwad",
    "Bhosale",
    "Salunkhe",
    "Sawant",
    "Mane",
    "Thorat",
    "Desai",
    "Kale",
    "Wagh",
    "Lokhande"
]


cities = [
    "Kolhapur",
    "Pune",
    "Mumbai",
    "Nashik",
    "Nagpur",
    "Satara",
    "Sangli",
    "Solapur",
    "Karad",
    "Panhala"
]


departments = [
    "CSE",
    "IT",
    "AIML",
    "ENTC",
    "Mechanical",
    "Civil"
]


years = [
    "First Year",
    "Second Year",
    "Third Year",
    "Final Year"
]


subjects = [
    "Data Structures",
    "Database Management",
    "Operating Systems",
    "Computer Networks",
    "Machine Learning",
    "Artificial Intelligence",
    "Web Development",
    "Python Programming",
    "Java Programming",
    "Cloud Computing"
]


# EXACTLY 50 COURSES

course_names = [
    "Data Structures",
    "Algorithms",
    "Database Management Systems",
    "Operating Systems",
    "Computer Networks",
    "Software Engineering",
    "Web Development",
    "Python Programming",
    "Java Programming",
    "C Programming",
    "C++ Programming",
    "Machine Learning",
    "Deep Learning",
    "Artificial Intelligence",
    "Natural Language Processing",
    "Computer Vision",
    "Cloud Computing",
    "Big Data Analytics",
    "Data Science",
    "Data Mining",
    "Cyber Security",
    "Information Security",
    "Mobile Application Development",
    "Internet of Things",
    "Blockchain Technology",
    "DevOps",
    "Docker and Kubernetes",
    "Distributed Systems",
    "Computer Graphics",
    "Human Computer Interaction",
    "Software Testing",
    "Agile Methodology",
    "Digital Image Processing",
    "Pattern Recognition",
    "Statistics for Data Science",
    "Business Intelligence",
    "Data Visualization",
    "Predictive Analytics",
    "Reinforcement Learning",
    "Generative AI",
    "Prompt Engineering",
    "Full Stack Development",
    "React Development",
    "Node.js Development",
    "Advanced SQL",
    "NoSQL Databases",
    "MongoDB",
    "Cloud Security",
    "Ethical Hacking",
    "Project Management"
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def random_name():

    return (
        random.choice(first_names)
        + " "
        + random.choice(last_names)
    )


def random_date():

    today = datetime.now()

    days_back = random.randint(
        0,
        120
    )

    return (
        today - timedelta(
            days=days_back
        )
    ).strftime("%Y-%m-%d")


def generate_cgpa():

    return round(
        random.uniform(
            6.0,
            9.8
        ),
        2
    )


# ============================================================
# STEP 1 — REMOVE OLD GENERATED DATA
# ============================================================

print("\n========================================")
print("CLEANING OLD GENERATED DATA")
print("========================================")


old_markers = [
    "seed_data_v1",
    "seed_data_v2",
    "seed_data_v3"
]


collections_to_clean = [
    "students",
    "teachers",
    "courses",
    "attendance",
    "fees"
]


for collection_name in collections_to_clean:

    result = db[collection_name].delete_many(
        {
            "seed_source": {
                "$in": old_markers
            }
        }
    )

    print(
        f"{collection_name}: "
        f"deleted {result.deleted_count} old generated records"
    )


# ============================================================
# STEP 2 — GENERATE STUDENTS
# ============================================================

print("\n========================================")
print("GENERATING STUDENTS")
print("========================================")


students = []


for i in range(
    NUMBER_OF_STUDENTS
):

    student = {

        "roll_no": 1001 + i,
        "student_id": 1001 + i,

        "name": random_name(),

        "department": random.choice(
            departments
        ),

        "year": random.choice(
            years
        ),

        "city": random.choice(
            cities
        ),

        "cgpa": generate_cgpa(),

        "seed_source": GENERATED_MARKER
    }

    students.append(student)


if students:

    db["students"].insert_many(
        students
    )


print(
    f"Inserted {len(students)} students"
)


# ============================================================
# STEP 3 — GENERATE TEACHERS
# ============================================================

print("\n========================================")
print("GENERATING TEACHERS")
print("========================================")


teachers = []


for i in range(
    NUMBER_OF_TEACHERS
):

    teacher = {

        "teacher_id": f"T{1001 + i}",

        "name": random_name(),

        "subject": random.choice(
            subjects
        ),

        "department": random.choice(
            departments
        ),

        "experience": random.randint(
            1,
            25
        ),

        "seed_source": GENERATED_MARKER
    }

    teachers.append(teacher)


if teachers:

    db["teachers"].insert_many(
        teachers
    )


print(
    f"Inserted {len(teachers)} teachers"
)


# ============================================================
# STEP 4 — GENERATE COURSES
# ============================================================

print("\n========================================")
print("GENERATING COURSES")
print("========================================")


if len(course_names) != NUMBER_OF_COURSES:

    raise ValueError(
        f"Expected {NUMBER_OF_COURSES} courses "
        f"but found {len(course_names)} course names."
    )


courses = []


for i in range(
    NUMBER_OF_COURSES
):

    course = {

        "course_id": f"C{1001 + i}",
        "course_code": f"C{1001 + i}",

        "course_name": course_names[i],

        "department": random.choice(
            departments
        ),

        "credits": random.choice(
            [2, 3, 4]
        ),

        "semester": random.randint(
            1,
            8
        ),

        "seed_source": GENERATED_MARKER
    }

    courses.append(course)


if courses:

    db["courses"].insert_many(
        courses
    )


print(
    f"Inserted {len(courses)} courses"
)


# ============================================================
# STEP 5 — GENERATE ATTENDANCE
# ============================================================

print("\n========================================")
print("GENERATING ATTENDANCE")
print("========================================")


attendance = []


for student in students:

    for _ in range(
        ATTENDANCE_PER_STUDENT
    ):

        record = {

            "roll_no": student["roll_no"],
            "student_id": student["student_id"],

            "subject": random.choice(
                subjects
            ),

            "date": random_date(),

            "status": random.choices(
                [
                    "Present",
                    "Absent"
                ],
                weights=[
                    4,
                    1
                ]
            )[0],

            "seed_source": GENERATED_MARKER
        }

        attendance.append(record)


# Insert in batches

batch_size = 2000


for i in range(
    0,
    len(attendance),
    batch_size
):

    batch = attendance[
        i:i + batch_size
    ]

    db["attendance"].insert_many(
        batch
    )


print(
    f"Inserted {len(attendance)} attendance records"
)


# ============================================================
# STEP 6 — GENERATE FEES
# ============================================================

print("\n========================================")
print("GENERATING FEES")
print("========================================")


fees = []


for student in students:

    payment_status = random.choices(
        [
            "Paid",
            "Pending"
        ],
        weights=[
            3,
            1
        ]
    )[0]


    fee = {

        "roll_no": student["roll_no"],
        "student_id": student["student_id"],

        "student_name": student["name"],

        "amount": random.randint(
            25000,
            60000
        ),

        "payment_status": payment_status,

        "payment_date": random_date(),

        "seed_source": GENERATED_MARKER
    }

    fees.append(fee)


if fees:

    db["fees"].insert_many(
        fees
    )


print(
    f"Inserted {len(fees)} fee records"
)


# ============================================================
# STEP 7 — CREATE INDEXES
# ============================================================

print("\n========================================")
print("CREATING INDEXES")
print("========================================")


db["students"].create_index(
    "roll_no"
)

db["students"].create_index(
    "department"
)

db["teachers"].create_index(
    "teacher_id"
)

db["teachers"].create_index(
    "department"
)

db["courses"].create_index(
    "course_id"
)

db["courses"].create_index(
    "department"
)

db["attendance"].create_index(
    "roll_no"
)

db["attendance"].create_index(
    "status"
)

db["fees"].create_index(
    "roll_no"
)

db["fees"].create_index(
    "payment_status"
)


# ============================================================
# STEP 8 — FINAL COUNTS
# ============================================================

print("\n========================================")
print("FINAL DATABASE COUNTS")
print("========================================")


students_count = db["students"].count_documents({})

teachers_count = db["teachers"].count_documents({})

courses_count = db["courses"].count_documents({})

attendance_count = db["attendance"].count_documents({})

fees_count = db["fees"].count_documents({})


print(
    f"Students:    {students_count}"
)

print(
    f"Teachers:    {teachers_count}"
)

print(
    f"Courses:     {courses_count}"
)

print(
    f"Attendance:  {attendance_count}"
)

print(
    f"Fees:        {fees_count}"
)


print("\n========================================")
print("DATASET GENERATION COMPLETED")
print("========================================")