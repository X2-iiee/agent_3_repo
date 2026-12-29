"""
CrewAI tools for RepoPilot AI.
Each tool wraps the public GitHub REST API client and records execution events
for the Agent Activity panel.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from github_client import GitHubAPIError, GitHubClient, parse_repo_url

ActivityCallback = Callable[[Dict[str, Any]], None]


def _make_event(tool_name: str, repo_input: str, status: str, summary: str) -> Dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        "tool": tool_name,
        "input": repo_input,
        "status": status,
        "summary": summary,
    }


class RepoInputSchema(BaseModel):
    """Input schema for repository inspection tools."""

    repo: str = Field(
        ...,
        description="GitHub repository URL (e.g., https://github.com/owner/repo) or 'owner/repo' string.",
    )


class RepositoryInfoTool(BaseTool):
    name: str = "Repository Info Tool"
    description: str = (
        "Fetches public GitHub repository metadata including name, description, "
        "stars, forks, open issues, watchers, owner, license, topics, and timestamps."
    )
    args_schema: Type[BaseModel] = RepoInputSchema
    client: Optional[GitHubClient] = None
    activity_log: List[Dict[str, Any]] = Field(default_factory=list)
    on_activity: Optional[ActivityCallback] = None

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, repo: str) -> str:
        gh = self.client or GitHubClient()
        try:
            owner, repo_name = parse_repo_url(repo)
            info = gh.get_repository_info(owner, repo_name)
            event = _make_event(
                self.name,
                f"{owner}/{repo_name}",
                "success",
                f"Fetched metadata ({info['stars']} stars, {info['forks']} forks, {info['open_issues']} open issues).",
            )
            self.activity_log.append(event)
            if self.on_activity:
                self.on_activity(event)
            return json.dumps(info, indent=2)
        except (ValueError, GitHubAPIError) as exc:
            event = _make_event(self.name, repo, "error", str(exc))
            self.activity_log.append(event)
            if self.on_activity:
                self.on_activity(event)
            return f"Error fetching repository info: {exc}"


class LanguageAnalyzerTool(BaseTool):
    name: str = "Language Analyzer Tool"
    description: str = (
        "Retrieves programming languages used in a public GitHub repository "
        "along with byte counts and percentage distribution."
    )
    args_schema: Type[BaseModel] = RepoInputSchema
    client: Optional[GitHubClient] = None
    activity_log: List[Dict[str, Any]] = Field(default_factory=list)
    on_activity: Optional[ActivityCallback] = None

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, repo: str) -> str:
        gh = self.client or GitHubClient()
        try:
            owner, repo_name = parse_repo_url(repo)
            langs = gh.get_languages(owner, repo_name)
            count = len(langs.get("breakdown", []))
            event = _make_event(
                self.name,
                f"{owner}/{repo_name}",
                "success",
                f"Analyzed {count} programming language(s) ({langs.get('total_bytes', 0):,} bytes).",
            )
            self.activity_log.append(event)
            if self.on_activity:
                self.on_activity(event)
            return json.dumps(langs, indent=2)
        except (ValueError, GitHubAPIError) as exc:
            event = _make_event(self.name, repo, "error", str(exc))
            self.activity_log.append(event)
            if self.on_activity:
                self.on_activity(event)
            return f"Error analyzing languages: {exc}"


class ReadmeReaderTool(BaseTool):
    name: str = "README Reader Tool"
    description: str = (
        "Fetches and decodes the README documentation of a public GitHub repository "
        "so it can be summarized and technically explained."
    )
    args_schema: Type[BaseModel] = RepoInputSchema
    client: Optional[GitHubClient] = None
    activity_log: List[Dict[str, Any]] = Field(default_factory=list)
    on_activity: Optional[ActivityCallback] = None

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, repo: str) -> str:
        gh = self.client or GitHubClient()
        try:
            owner, repo_name = parse_repo_url(repo)
            readme = gh.get_readme(owner, repo_name)
            if readme["found"]:
                summary = f"Fetched {readme['name']} ({len(readme['content']):,} chars)."
            else:
                summary = "No README found in repository."
            event = _make_event(self.name, f"{owner}/{repo_name}", "success", summary)
            self.activity_log.append(event)
            if self.on_activity:
                self.on_activity(event)
            return json.dumps(readme, indent=2)
        except (ValueError, GitHubAPIError) as exc:
            event = _make_event(self.name, repo, "error", str(exc))
            self.activity_log.append(event)
            if self.on_activity:
                self.on_activity(event)
            return f"Error reading README: {exc}"


def build_repo_tools(
    activity_log: Optional[List[Dict[str, Any]]] = None,
    on_activity: Optional[ActivityCallback] = None,
    client: Optional[GitHubClient] = None,
) -> List[BaseTool]:
    """Create the three real GitHub inspection tools sharing an activity log."""
    shared_log = activity_log if activity_log is not None else []
    gh = client or GitHubClient()
    return [
        RepositoryInfoTool(client=gh, activity_log=shared_log, on_activity=on_activity),
        LanguageAnalyzerTool(client=gh, activity_log=shared_log, on_activity=on_activity),
        ReadmeReaderTool(client=gh, activity_log=shared_log, on_activity=on_activity),
    ]
