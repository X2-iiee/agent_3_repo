"""
Optional MongoDB Atlas Long-Term Memory store for RepoPilot AI.
Stores user preferences and previously analyzed repositories.
Gracefully degrades to no-op mode when MongoDB is not configured.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError

    PYMONGO_AVAILABLE = True
except ImportError:
    MongoClient = None  # type: ignore[assignment]
    PyMongoError = Exception  # type: ignore[assignment]
    PYMONGO_AVAILABLE = False


class MongoMemoryStore:
    """Optional MongoDB Atlas persistence layer for preferences and repo history."""

    def __init__(
        self,
        mongo_uri: Optional[str] = None,
        db_name: str = "repopilot_ai",
        user_id: str = "default_user",
    ) -> None:
        self.mongo_uri = (mongo_uri or "").strip()
        self.db_name = db_name
        self.user_id = user_id
        self._client: Optional[Any] = None
        self._db: Optional[Any] = None
        self.connected = False
        self.last_error: Optional[str] = None

        if self.mongo_uri and PYMONGO_AVAILABLE:
            self._connect()
        elif self.mongo_uri and not PYMONGO_AVAILABLE:
            self.last_error = "pymongo is not installed. Run: pip install pymongo"

    def _connect(self) -> None:
        try:
            self._client = MongoClient(
                self.mongo_uri,
                serverSelectionTimeoutMS=4000,
                connectTimeoutMS=4000,
            )
            self._client.admin.command("ping")
            self._db = self._client[self.db_name]
            self.connected = True
            self.last_error = None
        except Exception as exc:
            self.connected = False
            self._client = None
            self._db = None
            self.last_error = f"MongoDB connection unavailable: {exc}"

    @property
    def is_enabled(self) -> bool:
        return self.connected and self._db is not None

    def save_preference(self, key: str, value: Any) -> bool:
        if not self.is_enabled:
            return False
        try:
            self._db.preferences.update_one(
                {"user_id": self.user_id},
                {
                    "$set": {
                        key: value,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                },
                upsert=True,
            )
            return True
        except PyMongoError as exc:
            self.last_error = str(exc)
            return False

    def load_preferences(self) -> Dict[str, Any]:
        if not self.is_enabled:
            return {}
        try:
            doc = self._db.preferences.find_one({"user_id": self.user_id}, {"_id": 0})
            return doc or {}
        except PyMongoError as exc:
            self.last_error = str(exc)
            return {}

    def save_analyzed_repo(
        self,
        repo_full_name: str,
        repo_info: Dict[str, Any],
        languages: Dict[str, Any],
        summary: str,
    ) -> bool:
        if not self.is_enabled:
            return False
        try:
            doc = {
                "user_id": self.user_id,
                "repo_full_name": repo_full_name,
                "repo_url": repo_info.get("html_url", ""),
                "description": repo_info.get("description", ""),
                "stars": repo_info.get("stars", 0),
                "forks": repo_info.get("forks", 0),
                "open_issues": repo_info.get("open_issues", 0),
                "primary_language": repo_info.get("primary_language", "Not specified"),
                "languages": languages.get("breakdown", []),
                "summary": summary[:4000],
                "analyzed_at": datetime.now(timezone.utc).isoformat(),
            }
            self._db.repositories.update_one(
                {"user_id": self.user_id, "repo_full_name": repo_full_name},
                {"$set": doc},
                upsert=True,
            )
            return True
        except PyMongoError as exc:
            self.last_error = str(exc)
            return False

    def get_recent_repos(self, limit: int = 10) -> List[Dict[str, Any]]:
        if not self.is_enabled:
            return []
        try:
            cursor = (
                self._db.repositories.find({"user_id": self.user_id}, {"_id": 0})
                .sort("analyzed_at", -1)
                .limit(limit)
            )
            return list(cursor)
        except PyMongoError as exc:
            self.last_error = str(exc)
            return []

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
            self._db = None
            self.connected = False
