# AI Resume Intelligence & Job Matcher

A Streamlit web application powered by **Google Gemini** (`gemini-3.5-flash-lite`) that analyzes resumes against job descriptions to compute weighted skill match scores, highlight missing skills, generate a personalized career roadmap and interview prep guide, and store past analyses locally in SQLite.

## Features

- **Dual Resume Input**: Upload a **PDF** or **TXT** resume, or paste plain text directly (plus a one-click sample demo).
- **Structured AI Extraction**: Extracts candidate profile details and job requirements using Pydantic JSON schemas via the `google-genai` SDK.
- **Smart Weighted Skill Matching**: Alias-aware matching (e.g., `JS` ↔ `JavaScript`, `Postgres` ↔ `PostgreSQL`, `K8s` ↔ `Kubernetes`, `AWS` ↔ `Amazon Web Services`) with configurable required/preferred weighting (default 70% / 30%).
- **AI Career Coach**: Generates strengths, priority skill gaps, step-by-step learning roadmaps, resume improvement tips, and role-specific interview questions.
- **Interactive Dashboard**: 5-tab layout (Overview with radial score gauge & Altair coverage chart, Skills Breakdown with filter & checklist, Career Coach, Candidate Profile, and Report Export in Markdown/JSON).
- **Local Analysis History**: Automatically saves, reloads, and deletes past analyses in SQLite (`database/history.db`).
- **Server Health Check**: Sidebar indicator and live ping button displaying Gemini connectivity and latency.

## Project Structure

```text
AI_Resume_Intelligence/
├── .streamlit/
│   └── config.toml          # UI theme & server settings
├── database/
│   └── db.py                # SQLite history persistence
├── modules/
│   ├── job_matcher.py       # JD extraction, alias normalization & scoring
│   ├── llm_engine.py        # Gemini client, retries, health check & resume analysis
│   ├── recommendations.py   # Career coach & interview prep generation
│   └── resume_parser.py     # PDF (PyMuPDF) & TXT parsing with metadata
├── app.py                   # Main Streamlit application
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
└── .gitignore
```

## Setup & Run

1. **Create & activate a virtual environment**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key**
   Copy `.env.example` to `.env` and add your key from Google AI Studio:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

4. **Start the app**
   ```powershell
   .\venv\Scripts\streamlit.exe run app.py
   ```
   Open `http://localhost:8501` in your browser.
