"""
RepoPilot AI – GitHub Repository Analyst Agent
Streamlit dashboard inspired by GitHub's clean dark/developer aesthetic.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from agent import (
    SUPPORTED_GEMINI_MODELS,
    analyze_repository,
    answer_followup_question,
    validate_gemini_api_key,
)
from github_client import GitHubAPIError, GitHubClient, parse_repo_url
from memory_store import MongoMemoryStore

st.set_page_config(
    page_title="RepoPilot AI – GitHub Analyst",
    page_icon="🐙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle GitHub-inspired styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .rp-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(56, 139, 253, 0.15);
        color: #58a6ff;
        border: 1px solid rgba(56, 139, 253, 0.35);
        margin-right: 0.35rem;
    }
    .rp-card {
        border: 1px solid rgba(139, 148, 158, 0.3);
        border-radius: 8px;
        padding: 0.9rem 1rem;
        background: rgba(110, 118, 129, 0.06);
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "messages": [],
        "repo_url": "",
        "repo_info": None,
        "repo_languages": None,
        "repo_readme": None,
        "analysis_report": "",
        "active_model": SUPPORTED_GEMINI_MODELS[0],
        "last_model_used": "",
        "activity_log": [],
        "api_key_valid": None,
        "api_key_status": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_secret_or_env(name: str) -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, "")


init_session_state()

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🐙 RepoPilot AI")
    st.caption("CrewAI + Gemini + GitHub REST API")

    st.divider()
    st.subheader("Gemini API Configuration")

    default_key = get_secret_or_env("GEMINI_API_KEY")
    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
        placeholder="AIza...",
        help="Your key is kept only in session memory and never hardcoded or logged.",
    )

    if st.button("Validate API Key", use_container_width=True):
        ok, msg = validate_gemini_api_key(api_key)
        st.session_state.api_key_valid = ok
        st.session_state.api_key_status = msg

    if st.session_state.api_key_valid is True:
        st.success(st.session_state.api_key_status)
    elif st.session_state.api_key_valid is False:
        st.error(st.session_state.api_key_status)

    selected_model = st.selectbox(
        "Preferred Gemini Model",
        options=SUPPORTED_GEMINI_MODELS,
        index=SUPPORTED_GEMINI_MODELS.index(st.session_state.active_model),
        help="Automatically falls back to other supported models on 429/503 errors.",
    )
    st.session_state.active_model = selected_model

    st.divider()
    st.subheader("Optional MongoDB Memory")
    default_mongo = get_secret_or_env("MONGODB_URI")
    mongo_uri = st.text_input(
        "MongoDB Atlas URI (Optional)",
        value=default_mongo,
        type="password",
        placeholder="mongodb+srv://...",
        help="Optional long-term memory for preferences & repo history. App works fully without it.",
    )
    memory_store = MongoMemoryStore(mongo_uri=mongo_uri)
    if mongo_uri:
        if memory_store.is_enabled:
            st.success("MongoDB Atlas connected.")
        else:
            st.warning(memory_store.last_error or "MongoDB unavailable. Running in session mode.")
    else:
        st.info("Running in Short-Term Session Memory mode.")

    if memory_store.is_enabled:
        recent = memory_store.get_recent_repos(limit=5)
        if recent:
            st.caption("Previously Analyzed (MongoDB)")
            for item in recent:
                st.markdown(f"- `{item.get('repo_full_name', '')}` ({item.get('stars', 0):,} ★)")

    st.divider()
    col_new, col_clear = st.columns(2)
    with col_new:
        if st.button("New Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col_clear:
        if st.button("Clear Analysis", use_container_width=True):
            st.session_state.repo_info = None
            st.session_state.repo_languages = None
            st.session_state.repo_readme = None
            st.session_state.analysis_report = ""
            st.session_state.activity_log = []
            st.session_state.messages = []
            st.session_state.last_model_used = ""
            st.rerun()

# ---------- Main Header & Input ----------
st.markdown("## RepoPilot AI – GitHub Repository Analyst Agent")
st.write(
    "Inspect any public GitHub repository with a CrewAI `RepositoryAnalystAgent` backed by "
    "real GitHub REST API tools and Gemini."
)

input_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
with input_col:
    repo_url_input = st.text_input(
        "GitHub Repository URL or owner/repo",
        value=st.session_state.repo_url,
        placeholder="https://github.com/streamlit/streamlit",
    )
with btn_col:
    analyze_clicked = st.button("Analyze Repository", type="primary", use_container_width=True)

if analyze_clicked:
    if not api_key.strip():
        st.error("Please enter your Gemini API key in the sidebar before analyzing.")
    elif not repo_url_input.strip():
        st.error("Please enter a GitHub repository URL or owner/repo.")
    else:
        try:
            owner, repo_name = parse_repo_url(repo_url_input)
            normalized_url = f"https://github.com/{owner}/{repo_name}"
            st.session_state.repo_url = normalized_url
            st.session_state.activity_log = []

            gh_client = GitHubClient()
            with st.status(f"Analyzing {owner}/{repo_name}...", expanded=True) as status:
                st.write("Fetching repository metadata, languages, and README...")
                info = gh_client.get_repository_info(owner, repo_name)
                langs = gh_client.get_languages(owner, repo_name)
                readme = gh_client.get_readme(owner, repo_name)

                st.session_state.repo_info = info
                st.session_state.repo_languages = langs
                st.session_state.repo_readme = readme

                st.write("Running CrewAI `RepositoryAnalystAgent` with Gemini...")
                report, model_used = analyze_repository(
                    repo_url=normalized_url,
                    api_key=api_key.strip(),
                    preferred_model=st.session_state.active_model,
                    activity_log=st.session_state.activity_log,
                )
                st.session_state.analysis_report = report
                st.session_state.last_model_used = model_used
                st.session_state.messages = [
                    {
                        "role": "assistant",
                        "content": report,
                    }
                ]

                if memory_store.is_enabled:
                    memory_store.save_preference("preferred_model", st.session_state.active_model)
                    memory_store.save_analyzed_repo(
                        repo_full_name=info["full_name"],
                        repo_info=info,
                        languages=langs,
                        summary=report,
                    )

                status.update(
                    label=f"Analysis complete for {info['full_name']} (via {model_used})",
                    state="complete",
                    expanded=False,
                )
        except (ValueError, GitHubAPIError) as exc:
            st.error(f"Repository error: {exc}")
        except Exception as exc:
            st.error(f"Agent execution failed: {exc}")

# ---------- Dashboard Content ----------
repo_info = st.session_state.repo_info
repo_langs = st.session_state.repo_languages
repo_readme = st.session_state.repo_readme

if repo_info:
    st.divider()
    header_l, header_r = st.columns([5, 1])
    with header_l:
        st.markdown(f"### [{repo_info['full_name']}]({repo_info['html_url']})")
        st.write(repo_info["description"])
        badges = [
            f"<span class='rp-badge'>Owner: {repo_info['owner']}</span>",
            f"<span class='rp-badge'>Branch: {repo_info['default_branch']}</span>",
            f"<span class='rp-badge'>License: {repo_info['license']}</span>",
        ]
        if st.session_state.last_model_used:
            badges.append(
                f"<span class='rp-badge'>Model: {st.session_state.last_model_used}</span>"
            )
        st.markdown("".join(badges), unsafe_allow_html=True)
    with header_r:
        if repo_info.get("owner_avatar"):
            st.image(repo_info["owner_avatar"], width=72)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stars", f"{repo_info['stars']:,}")
    m2.metric("Forks", f"{repo_info['forks']:,}")
    m3.metric("Open Issues", f"{repo_info['open_issues']:,}")
    m4.metric("Primary Language", repo_info["primary_language"])

    main_col, activity_col = st.columns([2.2, 1])

    with main_col:
        tab_summary, tab_langs, tab_readme = st.tabs(
            ["Technical Analysis", "Language Breakdown", "Raw README"]
        )

        with tab_summary:
            if st.session_state.analysis_report:
                st.markdown(st.session_state.analysis_report)
            else:
                st.info("No analysis report generated yet.")

        with tab_langs:
            breakdown: List[Dict[str, Any]] = (repo_langs or {}).get("breakdown", [])
            if breakdown:
                df = pd.DataFrame(breakdown)
                st.bar_chart(df.set_index("language")["percentage"], horizontal=False)
                st.dataframe(
                    df.rename(
                        columns={
                            "language": "Language",
                            "bytes": "Bytes",
                            "percentage": "Percentage (%)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No programming language statistics reported for this repository.")

        with tab_readme:
            if repo_readme and repo_readme.get("found"):
                st.caption(f"Source: `{repo_readme.get('path', 'README.md')}`")
                st.markdown(repo_readme["content"])
            else:
                st.info("This repository does not have a README file.")

    with activity_col:
        st.markdown("#### Agent Activity Panel")
        st.caption("Real tool executions recorded during CrewAI runs.")
        if st.session_state.activity_log:
            for event in reversed(st.session_state.activity_log):
                icon = "✅" if event.get("status") == "success" else "❌"
                st.markdown(
                    f"""
                    <div class="rp-card">
                        <strong>{icon} {event.get('tool', 'Tool')}</strong><br/>
                        <small>{event.get('timestamp', '')} · <code>{event.get('input', '')}</code></small><br/>
                        <span>{event.get('summary', '')}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No tool executions logged yet.")

    # ---------- Chat Interface ----------
    st.divider()
    st.subheader("Ask Follow-up Questions")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask about architecture, setup, languages, or next steps...")
    if user_prompt:
        if not api_key.strip():
            st.error("Please provide your Gemini API key in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("RepositoryAnalystAgent is thinking..."):
                    try:
                        reply, model_used = answer_followup_question(
                            question=user_prompt,
                            repo_url=st.session_state.repo_url,
                            repo_context=st.session_state.analysis_report,
                            chat_history=st.session_state.messages[:-1],
                            api_key=api_key.strip(),
                            preferred_model=st.session_state.active_model,
                            activity_log=st.session_state.activity_log,
                        )
                        st.session_state.last_model_used = model_used
                        st.markdown(reply)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": reply}
                        )
                    except Exception as exc:
                        st.error(f"Error generating answer: {exc}")
else:
    st.info("Enter a public GitHub repository URL above and click **Analyze Repository** to begin.")
