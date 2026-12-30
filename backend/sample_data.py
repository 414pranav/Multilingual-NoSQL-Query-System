"""Idempotent small sample dataset loader (reads MONGO_URL and DATABASE_NAME from .env)."""

import os

from dotenv import load_dotenv
from pymongo import MongoClient


load_dotenv()

MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017/")
DATABASE_NAME = os.getenv("DATABASE_NAME", "college_db")


def load_sample_data() -> None:
    client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=5000)
    try:
        db = client[DATABASE_NAME]

        teachers = [
            {"teacher_id": "T101", "name": "Amit Patil", "subject": "Python", "department": "CSE", "experience": 8},
            {"teacher_id": "T102", "name": "Sneha Shah", "subject": "Database Management", "department": "CSE", "experience": 5},
            {"teacher_id": "T103", "name": "Rahul Desai", "subject": "Electronics", "department": "ECE", "experience": 6},
        ]
        for item in teachers:
            db.teachers.replace_one({"teacher_id": item["teacher_id"]}, item, upsert=True)

        courses = [
            {"course_id": "C101", "course_name": "Python Programming", "department": "CSE", "credits": 4, "semester": 5},
            {"course_id": "C102", "course_name": "Data Science", "department": "CSE", "credits": 3, "semester": 6},
            {"course_id": "C103", "course_name": "Digital Electronics", "department": "ECE", "credits": 4, "semester": 5},
        ]
        for item in courses:
            db.courses.replace_one({"course_id": item["course_id"]}, item, upsert=True)

        attendance = [
            {"roll_no": 101, "subject": "Python", "date": "2026-10-01", "status": "Present"},
            {"roll_no": 102, "subject": "Python", "date": "2026-10-01", "status": "Absent"},
            {"roll_no": 103, "subject": "Electronics", "date": "2026-10-01", "status": "Present"},
        ]
        for item in attendance:
            db.attendance.update_one(
                {"roll_no": item["roll_no"], "subject": item["subject"], "date": item["date"]},
                {"$set": item},
                upsert=True,
            )

        fees = [
            {"roll_no": 101, "student_name": "Pranav", "amount": 50000, "payment_status": "Paid", "payment_date": "2026-09-15"},
            {"roll_no": 102, "student_name": "Sahil", "amount": 50000, "payment_status": "Pending", "payment_date": None},
            {"roll_no": 103, "student_name": "Rahul", "amount": 45000, "payment_status": "Paid", "payment_date": "2026-09-20"},
        ]
        for item in fees:
            db.fees.replace_one({"roll_no": item["roll_no"]}, item, upsert=True)

        print("Sample data loaded successfully.")
        print("Teachers:", db.teachers.count_documents({}))
        print("Courses:", db.courses.count_documents({}))
        print("Attendance:", db.attendance.count_documents({}))
        print("Fees:", db.fees.count_documents({}))
    finally:
        client.close()


if __name__ == "__main__":
    load_sample_data()
