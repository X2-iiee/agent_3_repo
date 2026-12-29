# RepoPilot AI – GitHub Repository Analyst Agent

**RepoPilot AI** is an interactive GitHub repository analyst built with **Python 3.12**, **Streamlit**, **CrewAI**, **Google Gemini**, and the **GitHub public REST API**.

It uses a single intelligent CrewAI agent named **`RepositoryAnalystAgent`** equipped with three real tools to inspect public repositories and answer follow-up technical questions in a GitHub-inspired dashboard.

## Features

- **Three Real GitHub REST API Tools** (no GitHub token required for public repos):
  1. **Repository Info Tool** – Fetches name, owner, description, stars, forks, open issues, watchers, branch, license, and topics.
  2. **Language Analyzer Tool** – Retrieves programming languages, byte counts, and percentage distribution.
  3. **README Reader Tool** – Fetches and base64-decodes repository README documentation.
- **GitHub-Inspired Dashboard**:
  - Repository URL input & Analyze Repository button
  - Metrics cards (stars, forks, open issues, primary language)
  - Language breakdown bar chart & table
  - README summary, raw README viewer, and technical explanation
  - Interactive follow-up chat interface
  - **Agent Activity Panel** showing real tool executions
  - **New Chat** and **Clear Analysis** buttons
- **AI, Memory & Resilience**:
  - Gemini API integration through CrewAI with sidebar key input & validation
  - Short-term memory via Streamlit session state
  - Optional **MongoDB Atlas** long-term memory for user preferences & analyzed repo history (app works fully without MongoDB)
  - Exponential backoff on Gemini `429` / `503` errors and automatic fallback across supported models (`gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-2.5-flash`)

## Project Structure

```
RepoPilot_AI/
├── app.py              # Streamlit UI dashboard & chat interface
├── agent.py            # CrewAI RepositoryAnalystAgent + Gemini backoff/fallbacks
├── tools.py            # Three CrewAI tools wrapping GitHubClient
├── github_client.py    # Public GitHub REST API client
├── memory_store.py     # Optional MongoDB Atlas long-term memory
├── requirements.txt    # Python 3.12 compatible dependencies
└── README.md           # Documentation & browser deployment guide
```

## Quick Local Run

1. **Create a Python 3.12 virtual environment and install dependencies:**
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Start the app:**
   ```bash
   streamlit run app.py
   ```
3. **Enter your Gemini API key** in the sidebar (from [Google AI Studio](https://aistudio.google.com/apikey)), click **Validate API Key**, paste any public GitHub repository URL, and click **Analyze Repository**.

## Beginner-Friendly Browser Deployment (GitHub + Streamlit Community Cloud)

No terminal or local Git commands are required:

1. **Get a Gemini API Key**:
   - Visit [Google AI Studio](https://aistudio.google.com/apikey), sign in with Google, and click **Create API key**. Copy it somewhere safe.
2. **Create a GitHub Repository**:
   - Sign in at [github.com](https://github.com) and click **New repository**.
   - Name it `repopilot-ai`, choose **Public**, and click **Create repository**.
3. **Upload the 7 Project Files**:
   - Unzip `RepoPilot_AI.zip` on your computer.
   - On your new GitHub repository page, click **uploading an existing file**.
   - Drag and drop all 7 files (`app.py`, `agent.py`, `tools.py`, `github_client.py`, `memory_store.py`, `requirements.txt`, `README.md`) at the root of the repo and click **Commit changes**.
4. **Deploy on Streamlit Community Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
   - Click **Create app** → **Yup, I have an app**.
   - Select your `repopilot-ai` repository, branch `main`, and main file path `app.py`.
   - Click **Advanced settings**, select **Python 3.12**, and optionally add your secrets in TOML format:
     ```toml
     GEMINI_API_KEY = "your-gemini-api-key-here"
     # Optional:
     MONGODB_URI = "mongodb+srv://user:password@cluster.mongodb.net/"
     ```
   - Click **Deploy!** — your app will be live in a couple of minutes.

## Notes on Credentials & Rate Limits

- Never hardcode or commit API keys or MongoDB URIs to GitHub.
- Unauthenticated GitHub REST API requests are limited to **60 requests per hour per IP**.
- MongoDB Atlas is completely optional; leave the URI blank to use session-only memory.
