import logging
from typing import Optional

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import PyMongoError

from .config import settings
from .schema import ALLOWED_COLLECTIONS


logger = logging.getLogger("multilingual_nosql.database")


class DatabaseManager:
    """Manages the MongoDB connection lifecycle, collection access, and indexes."""

    def __init__(self) -> None:
        self.client: Optional[MongoClient] = MongoClient(
            settings.mongo_url,
            serverSelectionTimeoutMS=settings.mongo_timeout_ms,
            connectTimeoutMS=settings.mongo_timeout_ms,
            socketTimeoutMS=max(settings.mongo_timeout_ms * 2, 10000),
        )
        self.db: Optional[Database] = self.client[settings.database_name]

    def ping(self) -> bool:
        """Verify that MongoDB is reachable."""
        if self.client is None:
            return False
        self.client.admin.command("ping")
        return True

    def close(self) -> None:
        """Close the MongoDB client cleanly."""
        if self.client is not None:
            self.client.close()
            self.client = None
            self.db = None

    def ensure_connected(self) -> Database:
        """Return the active Database instance, recreating the client if closed."""
        if self.client is None or self.db is None:
            self.client = MongoClient(
                settings.mongo_url,
                serverSelectionTimeoutMS=settings.mongo_timeout_ms,
                connectTimeoutMS=settings.mongo_timeout_ms,
                socketTimeoutMS=max(settings.mongo_timeout_ms * 2, 10000),
            )
            self.db = self.client[settings.database_name]
        return self.db

    def collection(self, name: str) -> Collection:
        """Return a MongoDB collection by name."""
        return self.ensure_connected()[name]

    def allowed_collection(self, name: str) -> Optional[Collection]:
        """Return an allowlisted query collection, or None if not permitted."""
        if name not in ALLOWED_COLLECTIONS:
            return None
        return self.collection(name)

    def initialize_indexes(self) -> None:
        """Ensure read-performance indexes exist without failing startup on partial errors."""
        db = self.ensure_connected()
        index_specs = [
            ("students", "student_id"),
            ("students", "department"),
            ("students", "city"),
            ("students", [("department", 1), ("year", 1)]),
            ("teachers", "teacher_id"),
            ("teachers", "department"),
            ("teachers", "subject"),
            ("courses", "course_id"),
            ("courses", "course_name"),
            ("courses", "department"),
            ("attendance", "roll_no"),
            ("attendance", "subject"),
            ("attendance", "status"),
            ("fees", "roll_no"),
            ("fees", "payment_status"),
            ("exams", "student_id"),
            ("exams", "department"),
            ("exams", "course_name"),
            ("exams", "marks"),
            ("exams", "result"),
            ("query_history", "created_at"),
        ]
        for coll_name, spec in index_specs:
            try:
                db[coll_name].create_index(spec)
            except PyMongoError as exc:
                logger.warning("Index creation skipped for %s (%s): %s", coll_name, spec, type(exc).__name__)


database_manager = DatabaseManager()
