"""
GitHub REST API client for RepoPilot AI.
Uses public GitHub REST API v3 endpoints (no API key required for public repos).
"""

from __future__ import annotations

import base64
import re
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import requests

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_TIMEOUT = 15
DEFAULT_HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "RepoPilot-AI/1.0",
}


class GitHubAPIError(Exception):
    """Raised when a GitHub API request fails or returns an error status."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def parse_repo_url(repo_input: str) -> Tuple[str, str]:
    """
    Parse a GitHub repository URL or 'owner/repo' string into (owner, repo).

    Raises:
        ValueError: If the input cannot be parsed into a valid owner/repo pair.
    """
    raw = (repo_input or "").strip()
    if not raw:
        raise ValueError("Please enter a GitHub repository URL or owner/repo.")

    # Handle shorthand "owner/repo"
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", raw):
        owner, repo = raw.split("/", 1)
        return owner, repo.removesuffix(".git")

    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw

    parsed = urlparse(raw)
    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise ValueError("URL must point to github.com (e.g., https://github.com/owner/repo).")

    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError("URL must include both owner and repository name.")

    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    if not owner or not repo:
        raise ValueError("Invalid GitHub repository owner or name.")

    return owner, repo


class GitHubClient:
    """Lightweight synchronous client for public GitHub REST API endpoints."""

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)

    def _get(self, path: str) -> Dict[str, Any]:
        url = f"{GITHUB_API_BASE}{path}"
        try:
            response = self.session.get(url, timeout=self.timeout)
        except requests.Timeout as exc:
            raise GitHubAPIError(f"GitHub API request timed out for {path}.") from exc
        except requests.RequestException as exc:
            raise GitHubAPIError(f"Network error contacting GitHub API: {exc}") from exc

        if response.status_code == 404:
            raise GitHubAPIError(
                "Repository or resource not found (404). Make sure it exists and is public.",
                status_code=404,
            )
        if response.status_code == 403:
            remaining = response.headers.get("X-RateLimit-Remaining", "")
            if remaining == "0":
                raise GitHubAPIError(
                    "GitHub unauthenticated API rate limit reached (60 req/hr). Please wait and retry.",
                    status_code=403,
                )
            raise GitHubAPIError(
                "Access denied by GitHub API (403). Private repositories are not supported without a token.",
                status_code=403,
            )
        if response.status_code >= 400:
            raise GitHubAPIError(
                f"GitHub API error ({response.status_code}): {response.text[:200]}",
                status_code=response.status_code,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise GitHubAPIError("Invalid JSON response received from GitHub API.") from exc

    def get_repository_info(self, owner: str, repo: str) -> Dict[str, Any]:
        """Fetch core metadata for a public repository."""
        data = self._get(f"/repos/{owner}/{repo}")
        owner_data = data.get("owner") or {}
        license_data = data.get("license") or {}
        return {
            "name": data.get("name", repo),
            "full_name": data.get("full_name", f"{owner}/{repo}"),
            "owner": owner_data.get("login", owner),
            "owner_avatar": owner_data.get("avatar_url", ""),
            "owner_url": owner_data.get("html_url", f"https://github.com/{owner}"),
            "description": data.get("description") or "No description provided.",
            "html_url": data.get("html_url", f"https://github.com/{owner}/{repo}"),
            "homepage": data.get("homepage") or "",
            "stars": int(data.get("stargazers_count", 0)),
            "forks": int(data.get("forks_count", 0)),
            "open_issues": int(data.get("open_issues_count", 0)),
            "watchers": int(data.get("subscribers_count", data.get("watchers_count", 0))),
            "default_branch": data.get("default_branch", "main"),
            "primary_language": data.get("language") or "Not specified",
            "topics": data.get("topics") or [],
            "license": license_data.get("spdx_id") or license_data.get("name") or "None",
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
            "size_kb": int(data.get("size", 0)),
            "archived": bool(data.get("archived", False)),
        }

    def get_languages(self, owner: str, repo: str) -> Dict[str, Any]:
        """Fetch programming language byte counts and compute percentages."""
        raw_langs = self._get(f"/repos/{owner}/{repo}/languages")
        total_bytes = sum(int(v) for v in raw_langs.values()) if raw_langs else 0
        breakdown = []
        if total_bytes > 0:
            for lang, byte_count in sorted(raw_langs.items(), key=lambda x: x[1], reverse=True):
                pct = round((int(byte_count) / total_bytes) * 100.0, 2)
                breakdown.append(
                    {"language": lang, "bytes": int(byte_count), "percentage": pct}
                )
        return {
            "total_bytes": total_bytes,
            "languages": raw_langs,
            "breakdown": breakdown,
        }

    def get_readme(self, owner: str, repo: str) -> Dict[str, Any]:
        """Fetch and base64-decode the repository README."""
        try:
            data = self._get(f"/repos/{owner}/{repo}/readme")
        except GitHubAPIError as exc:
            if exc.status_code == 404:
                return {
                    "found": False,
                    "name": None,
                    "path": None,
                    "html_url": None,
                    "content": "",
                    "truncated": False,
                }
            raise

        encoded = data.get("content", "")
        encoding = (data.get("encoding") or "").lower()
        decoded = ""
        if encoded and encoding == "base64":
            try:
                decoded = base64.b64decode(encoded).decode("utf-8", errors="replace")
            except Exception:
                decoded = ""
        elif encoded:
            decoded = str(encoded)

        max_chars = 16000
        truncated = len(decoded) > max_chars
        if truncated:
            decoded = decoded[:max_chars] + "\n\n... [README truncated for analysis] ..."

        return {
            "found": True,
            "name": data.get("name", "README.md"),
            "path": data.get("path", "README.md"),
            "html_url": data.get("html_url", ""),
            "content": decoded,
            "truncated": truncated,
        }
