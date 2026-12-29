"""
CrewAI RepositoryAnalystAgent powered by Google Gemini with:
- Exponential backoff for HTTP 429 / 503 transient errors
- Automatic fallback across supported Gemini models
- API key validation helper
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from crewai import Agent, Crew, LLM, Process, Task

from tools import ActivityCallback, build_repo_tools

# Supported Gemini models in priority order (primary -> fallbacks)
SUPPORTED_GEMINI_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

TRANSIENT_ERROR_MARKERS = (
    "429",
    "503",
    "resource_exhausted",
    "rate limit",
    "quota",
    "overloaded",
    "temporarily unavailable",
    "service unavailable",
)


def _is_transient_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in TRANSIENT_ERROR_MARKERS)


def validate_gemini_api_key(api_key: str) -> Tuple[bool, str]:
    """
    Validate Gemini API key format and optionally verify via Google AI Studio
    models endpoint without consuming generation quota.
    """
    import requests

    cleaned = (api_key or "").strip()
    if not cleaned:
        return False, "Gemini API key is empty."
    if len(cleaned) < 20 or not cleaned.startswith("AIza"):
        return False, "API key format looks invalid (expected a key starting with 'AIza')."

    try:
        resp = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": cleaned},
            timeout=10,
        )
        if resp.status_code == 200:
            return True, "Gemini API key validated successfully."
        if resp.status_code in (400, 401, 403):
            return False, f"Invalid or unauthorized Gemini API key (HTTP {resp.status_code})."
        if resp.status_code in (429, 503):
            return True, f"Key accepted, though API is temporarily busy (HTTP {resp.status_code})."
        return False, f"Validation returned HTTP {resp.status_code}."
    except requests.RequestException as exc:
        return False, f"Could not reach Gemini API to validate key: {exc}"


def _build_gemini_llm(api_key: str, model_name: str, temperature: float = 0.3) -> LLM:
    """Instantiate a CrewAI LLM configured for Google Gemini."""
    os.environ["GEMINI_API_KEY"] = api_key
    full_model = model_name if model_name.startswith("gemini/") else f"gemini/{model_name}"
    return LLM(
        model=full_model,
        api_key=api_key,
        temperature=temperature,
    )


def create_repository_analyst_agent(
    api_key: str,
    model_name: str,
    tools: List[Any],
    verbose: bool = False,
) -> Agent:
    """Create the single intelligent CrewAI agent named RepositoryAnalystAgent."""
    llm = _build_gemini_llm(api_key=api_key, model_name=model_name)
    return Agent(
        name="RepositoryAnalystAgent",
        role="Senior GitHub Repository Analyst",
        goal=(
            "Analyze public GitHub repositories accurately using the Repository Info Tool, "
            "Language Analyzer Tool, and README Reader Tool. Provide clear, grounded, "
            "technical explanations and answer follow-up developer questions."
        ),
        backstory=(
            "You are RepositoryAnalystAgent, a methodical software engineer and open-source "
            "analyst. You always rely on real data returned by your GitHub API tools rather "
            "than guessing. You summarize architecture, tech stack, adoption metrics, and "
            "documentation clearly for developers."
        ),
        tools=tools,
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
        max_iter=6,
    )


def _run_crew_with_fallback(
    api_key: str,
    preferred_model: str,
    task_description: str,
    expected_output: str,
    activity_log: List[Dict[str, Any]],
    on_activity: Optional[ActivityCallback] = None,
    max_retries_per_model: int = 2,
    base_delay: float = 1.5,
) -> Tuple[str, str]:
    """
    Execute a single-agent CrewAI task with exponential backoff on 429/503 errors
    and automatic fallback across supported Gemini models.

    Returns:
        (output_text, model_used)
    """
    models_to_try = [preferred_model] + [
        m for m in SUPPORTED_GEMINI_MODELS if m != preferred_model
    ]
    last_error: Optional[Exception] = None

    for model_name in models_to_try:
        for attempt in range(max_retries_per_model + 1):
            try:
                tools = build_repo_tools(activity_log=activity_log, on_activity=on_activity)
                agent = create_repository_analyst_agent(
                    api_key=api_key,
                    model_name=model_name,
                    tools=tools,
                    verbose=False,
                )
                task = Task(
                    description=task_description,
                    expected_output=expected_output,
                    agent=agent,
                )
                crew = Crew(
                    agents=[agent],
                    tasks=[task],
                    process=Process.sequential,
                    verbose=False,
                )
                result = crew.kickoff()
                return str(result), model_name
            except Exception as exc:
                last_error = exc
                if _is_transient_error(exc) and attempt < max_retries_per_model:
                    delay = base_delay * (2 ** attempt)
                    time.sleep(delay)
                    continue
                if _is_transient_error(exc):
                    # Try the next fallback model
                    break
                # Non-transient error (e.g., bad API key) stops immediately
                raise

    raise RuntimeError(
        f"All Gemini models failed after retries. Last error: {last_error}"
    )


def analyze_repository(
    repo_url: str,
    api_key: str,
    preferred_model: str = "gemini-3.8-flash",
    activity_log: Optional[List[Dict[str, Any]]] = None,
    on_activity: Optional[ActivityCallback] = None,
) -> Tuple[str, str]:
    """
    Run a full repository analysis using RepositoryAnalystAgent and all 3 tools.
    """
    log = activity_log if activity_log is not None else []
    task_description = (
        f"Analyze the public GitHub repository: {repo_url}\n\n"
        "You MUST use all three tools:\n"
        "1. Repository Info Tool — to get metadata, owner, stars, forks, open issues, and license.\n"
        "2. Language Analyzer Tool — to get programming languages and usage percentages.\n"
        "3. README Reader Tool — to fetch and decode the repository documentation.\n\n"
        "After gathering the tool outputs, produce a structured technical report containing:\n"
        "- **Overview**: What the repository does and who maintains it.\n"
        "- **Key Metrics**: Stars, forks, open issues, default branch, license.\n"
        "- **Tech Stack & Languages**: Breakdown of primary languages and what they indicate.\n"
        "- **README Summary**: Concise summary of features, installation, and usage.\n"
        "- **Technical Assessment**: Practical strengths, maturity signals, and potential questions to explore."
    )
    expected_output = (
        "A well-structured Markdown technical analysis grounded strictly in the tool outputs."
    )
    return _run_crew_with_fallback(
        api_key=api_key,
        preferred_model=preferred_model,
        task_description=task_description,
        expected_output=expected_output,
        activity_log=log,
        on_activity=on_activity,
    )


def answer_followup_question(
    question: str,
    repo_url: str,
    repo_context: str,
    chat_history: List[Dict[str, str]],
    api_key: str,
    preferred_model: str = "gemini-3.8-flash",
    activity_log: Optional[List[Dict[str, Any]]] = None,
    on_activity: Optional[ActivityCallback] = None,
) -> Tuple[str, str]:
    """
    Answer a follow-up technical question about the active repository,
    retaining short-term conversation context.
    """
    log = activity_log if activity_log is not None else []
    recent_turns = chat_history[-6:] if chat_history else []
    history_text = "\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in recent_turns
    )

    task_description = (
        f"You are answering a follow-up question about the GitHub repository: {repo_url}\n\n"
        f"Previous analysis summary / context:\n{repo_context[:4000]}\n\n"
        f"Recent conversation history:\n{history_text}\n\n"
        f"User Question: {question}\n\n"
        "Use your GitHub tools if you need fresh details from the repository, otherwise "
        "answer directly based on the verified repository context. Be accurate and concise."
    )
    expected_output = "A clear, accurate technical answer in Markdown."
    return _run_crew_with_fallback(
        api_key=api_key,
        preferred_model=preferred_model,
        task_description=task_description,
        expected_output=expected_output,
        activity_log=log,
        on_activity=on_activity,
    )
