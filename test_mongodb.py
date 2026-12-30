"""Quick MongoDB connectivity check (reads MONGO_URL and DATABASE_NAME from .env)."""

import os

from dotenv import load_dotenv
from pymongo import MongoClient


load_dotenv()

MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017/")
DATABASE_NAME = os.getenv("DATABASE_NAME", "college_db")


def check_connection() -> None:
    client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        db = client[DATABASE_NAME]
        print(f"Connected to MongoDB database '{DATABASE_NAME}' successfully!")
        for name in sorted(db.list_collection_names()):
            print(f"  - {name}: {db[name].count_documents({})} document(s)")
    finally:
        client.close()


if __name__ == "__main__":
    check_connection()
