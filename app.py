import html
import json
import time
from typing import Any, Optional

import altair as alt
import pandas as pd
import streamlit as st

from database.db import (
    delete_analysis,
    get_analysis,
    init_db,
    list_analyses,
    save_analysis,
    update_analysis_recommendations,
)
from modules.job_matcher import (
    JobRequirements,
    calculate_skill_match,
    extract_job_requirements,
    get_match_label,
)
from modules.llm_engine import (
    MODEL_NAME,
    CandidateProfile,
    analyze_resume,
    check_api_health,
    is_api_configured,
)
from modules.recommendations import (
    CareerRecommendations,
    generate_recommendations,
)
from modules.resume_parser import extract_resume_with_meta


# ---------------------------------------------------------------------------
# Sample demo data for instant one-click preview
# ---------------------------------------------------------------------------

SAMPLE_RESUME_TEXT = """Alex Rivera
San Francisco, CA | alex.rivera@example.com | github.com/alexrivera

SUMMARY
Backend-focused Software Engineer with 2+ years of experience building scalable REST APIs, data pipelines, and containerized web services in Python and SQL.

TECHNICAL SKILLS
Python, SQL, FastAPI, Django, PostgreSQL, Docker, Git, REST APIs, Linux, HTML, CSS, JavaScript, Pytest

EXPERIENCE
Junior Backend Engineer — Northstar Labs (2024 – Present)
- Designed and maintained FastAPI microservices backed by PostgreSQL serving 15k+ daily active users.
- Reduced average API response latency by 32% through query indexing and async request handling.
- Containerized backend services using Docker and automated unit test suites with Pytest.

Software Engineering Intern — BrightPath Analytics (2023 – 2024)
- Built ETL pipelines in Python and SQL to clean and load 500k+ daily event records.
- Collaborated with frontend engineers on REST API specifications and Swagger documentation.

PROJECTS
TaskFlow API — Built an async task scheduling API with FastAPI, PostgreSQL, SQLAlchemy, and Docker.
LogPulse CLI — Created a Python log-aggregation tool to flag recurring API latency spikes.

EDUCATION
B.S. in Computer Science — University of California, Davis (2024)

CERTIFICATIONS
AWS Certified Cloud Practitioner
"""

SAMPLE_JOB_DESCRIPTION = """Job Title: Backend Python Engineer

About the Role:
We are looking for a Backend Python Engineer with 2+ years of experience to help scale our core platform APIs and cloud infrastructure.

Required Qualifications:
- 2+ years of professional software development experience
- Bachelor's degree in Computer Science, Software Engineering, or related field
- Strong proficiency in Python, FastAPI, and PostgreSQL
- Experience building and maintaining REST APIs
- Hands-on experience with Docker, Kubernetes, and CI/CD pipelines
- Proficient with Git and automated testing

Preferred Qualifications:
- Experience with AWS (EC2, S3, RDS)
- Familiarity with Redis caching and message queues
- Knowledge of GraphQL
- Exposure to React or TypeScript
"""


# ---------------------------------------------------------------------------
# Styling & UI Helpers
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
    /* Global layout polish */
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Hide default Streamlit deploy bar clutter softly */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #7C3AED 100%);
        color: #FFFFFF;
        padding: 2rem 2.2rem;
        border-radius: 18px;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 30px rgba(79, 70, 229, 0.22);
    }
    .hero-eyebrow {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 999px;
        padding: 0.25rem 0.78rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin: 0 0 0.5rem 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: rgba(255, 255, 255, 0.88);
        line-height: 1.5;
        margin: 0 0 1.2rem 0;
        max-width: 720px;
    }
    .hero-steps {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .hero-step {
        background: rgba(15, 23, 42, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.83rem;
        font-weight: 500;
        color: #F8FAFC;
    }

    /* Section & KPI Cards */
    .surface-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
    }
    .card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
    }
    .card-caption {
        font-size: 0.84rem;
        color: #64748B;
        margin: 0;
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.28rem;
    }

    /* Skill pill badges */
    .badge-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.4rem;
    }
    .skill-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.32rem 0.78rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        border: 1px solid transparent;
        line-height: 1.25;
    }
    .badge-matched {
        background: #ECFDF5;
        color: #065F46;
        border-color: #A7F3D0;
    }
    .badge-missing {
        background: #FFF1F2;
        color: #9F1239;
        border-color: #FECDD3;
    }
    .badge-pref-match {
        background: #EFF6FF;
        color: #1E40AF;
        border-color: #BFDBFE;
    }
    .badge-pref-miss {
        background: #FFFBEB;
        color: #92400E;
        border-color: #FDE68A;
    }
    .badge-neutral {
        background: #F1F5F9;
        color: #334155;
        border-color: #CBD5E1;
    }

    /* Insight list cards */
    .insight-item {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #4F46E5;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.55rem;
        font-size: 0.92rem;
        line-height: 1.48;
        color: #1E293B;
    }
    .insight-item.strength { border-left-color: #10B981; background: #F0FDF4; border-color: #D1FAE5; }
    .insight-item.gap { border-left-color: #EF4444; background: #FEF2F2; border-color: #FECACA; }
    .insight-item.roadmap { border-left-color: #4F46E5; background: #EEF2FF; border-color: #C7D2FE; }
    .insight-item.resume { border-left-color: #F59E0B; background: #FFFBEB; border-color: #FDE68A; }
    .insight-item.interview { border-left-color: #0EA5E9; background: #F0F9FF; border-color: #BAE6FD; }

    /* Sidebar status pill */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.72rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .status-ok {
        background: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .status-bad {
        background: #FFF1F2;
        color: #9F1239;
        border: 1px solid #FECDD3;
    }

    /* Radial gauge container */
    .gauge-box {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }

    /* Subtle metadata strip */
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.5rem 0 0.75rem 0;
    }
    .meta-chip {
        background: #F1F5F9;
        color: #475569;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.2rem 0.6rem;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Tab bar refinement */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.55rem 1.05rem;
        font-weight: 600;
    }

    /* Primary button refinement */
    .stButton > button[kind="primary"] {
        border-radius: 10px;
        font-weight: 700;
        padding: 0.62rem 1.2rem;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.22);
    }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }
</style>
"""


def get_score_color(score: float) -> str:
    if score >= 80:
        return "#10B981"  # emerald
    if score >= 60:
        return "#4F46E5"  # indigo
    if score >= 40:
        return "#F59E0B"  # amber
    return "#EF4444"  # rose


def render_badges(skills: list[str], variant: str, empty_message: str) -> None:
    """Render safe HTML pill badges for a list of skills."""
    if not skills:
        st.caption(empty_message)
        return

    pills = "".join(
        f'<span class="skill-badge {variant}">{html.escape(skill)}</span>'
        for skill in skills
    )
    st.markdown(f'<div class="badge-wrap">{pills}</div>', unsafe_allow_html=True)


def render_insight_list(items: list[str], variant: str, empty_message: str) -> None:
    """Render styled insight cards safely."""
    if not items:
        st.caption(empty_message)
        return

    cards = "".join(
        f'<div class="insight-item {variant}">{html.escape(item)}</div>'
        for item in items
    )
    st.markdown(cards, unsafe_allow_html=True)


def render_score_gauge(score: float, label: str) -> None:
    """Render a crisp SVG radial donut gauge for the match score."""
    clamped = max(0.0, min(100.0, score))
    color = get_score_color(clamped)
    radius = 60
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - clamped / 100.0)

    svg = f"""
    <div class="gauge-box">
        <svg width="164" height="164" viewBox="0 0 160 160" role="img" aria-label="Match score {clamped:.1f}%">
            <circle cx="80" cy="80" r="{radius}" fill="none" stroke="#E2E8F0" stroke-width="14" />
            <circle
                cx="80" cy="80" r="{radius}" fill="none"
                stroke="{color}" stroke-width="14" stroke-linecap="round"
                stroke-dasharray="{circumference:.2f}"
                stroke-dashoffset="{dash_offset:.2f}"
                transform="rotate(-90 80 80)"
            />
            <text x="80" y="76" text-anchor="middle" font-size="30" font-weight="800" fill="#0F172A">{clamped:.0f}%</text>
            <text x="80" y="98" text-anchor="middle" font-size="11.5" font-weight="700" fill="{color}">{html.escape(label)}</text>
        </svg>
        <div style="font-size:0.8rem;color:#64748B;font-weight:600;margin-top:0.2rem;">Weighted Skill Match</div>
    </div>
    """
    st.markdown(svg, unsafe_allow_html=True)


def render_coverage_chart(result: dict[str, Any], req_total: int, pref_total: int) -> None:
    """Render an Altair horizontal stacked bar chart comparing Required vs Preferred skills."""
    rows = []
    if req_total > 0:
        matched_req = len(result["matched_required_skills"])
        missing_req = len(result["missing_required_skills"])
        rows.extend([
            {"Category": "Required Skills", "Status": "Matched", "Count": matched_req, "Percent": round(matched_req / req_total * 100, 1)},
            {"Category": "Required Skills", "Status": "Missing", "Count": missing_req, "Percent": round(missing_req / req_total * 100, 1)},
        ])
    if pref_total > 0:
        matched_pref = len(result["matched_preferred_skills"])
        missing_pref = len(result["missing_preferred_skills"])
        rows.extend([
            {"Category": "Preferred Skills", "Status": "Matched", "Count": matched_pref, "Percent": round(matched_pref / pref_total * 100, 1)},
            {"Category": "Preferred Skills", "Status": "Missing", "Count": missing_pref, "Percent": round(missing_pref / pref_total * 100, 1)},
        ])

    if not rows:
        st.caption("No skills detected in the job description to chart.")
        return

    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadius=4, height=28)
        .encode(
            x=alt.X("Percent:Q", title="Coverage (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Category:N", title=None, sort=["Required Skills", "Preferred Skills"]),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=["Matched", "Missing"], range=["#10B981", "#F43F5E"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Category:N", "Status:N", "Count:Q", alt.Tooltip("Percent:Q", format=".1f")],
        )
        .properties(height=155)
        .configure_view(strokeOpacity=0)
        .configure_axis(gridColor="#E2E8F0", labelColor="#334155", titleColor="#475569")
    )
    st.altair_chart(chart, width="stretch")


def build_markdown_report(analysis: dict[str, Any]) -> str:
    """Build a clean downloadable Markdown report from an analysis bundle."""
    profile = analysis["profile"]
    req = analysis["requirements"]
    res = analysis["match_result"]
    recs = analysis.get("recommendations")

    lines = [
        f"# AI Resume Intelligence Report — {req.get('job_title') or 'Target Role'}",
        "",
        f"- **Resume:** {analysis.get('resume_name', 'Resume')}",
        f"- **Analyzed:** {analysis.get('created_at', '')}",
        f"- **Match Score:** **{res.get('match_score', 0)}%** ({res.get('match_label', '')})",
        f"- **Required Skills Matched:** {len(res.get('matched_required_skills', []))} / {len(req.get('required_skills', []))}",
        f"- **Preferred Skills Matched:** {len(res.get('matched_preferred_skills', []))} / {len(req.get('preferred_skills', []))}",
        "",
        "## Job Snapshot",
        f"- **Title:** {req.get('job_title') or 'Not specified'}",
        f"- **Experience:** {req.get('required_experience') or 'Not specified'}",
        f"- **Education:** {', '.join(req.get('education_requirements', [])) or 'Not specified'}",
        "",
        "## Skills Breakdown",
        f"- **Matched Required:** {', '.join(res.get('matched_required_skills', [])) or 'None'}",
        f"- **Missing Required:** {', '.join(res.get('missing_required_skills', [])) or 'None'}",
        f"- **Matched Preferred:** {', '.join(res.get('matched_preferred_skills', [])) or 'None'}",
        f"- **Missing Preferred:** {', '.join(res.get('missing_preferred_skills', [])) or 'None'}",
        "",
    ]

    if recs:
        sections = [
            ("Candidate Strengths", recs.get("candidate_strengths", [])),
            ("Skill Gap Analysis", recs.get("skill_gap_analysis", [])),
            ("Learning Roadmap", recs.get("learning_roadmap", [])),
            ("Resume Improvements", recs.get("resume_improvements", [])),
            ("Interview Preparation Questions", recs.get("interview_questions", [])),
        ]
        for heading, items in sections:
            lines.append(f"## {heading}")
            if items:
                for item in items:
                    lines.append(f"- {item}")
            else:
                lines.append("- None generated.")
            lines.append("")

    lines.extend([
        "## Candidate Summary",
        profile.get("professional_summary") or "Not provided.",
        "",
        f"**Detected Skills:** {', '.join(profile.get('skills', [])) or 'None'}",
        "",
        "---",
        "*Generated by AI Resume Intelligence*",
    ])
    return "\n".join(lines)


def ensure_session_defaults() -> None:
    defaults: dict[str, Any] = {
        "analysis": None,
        "analysis_id": None,
        "jd_text": "",
        "resume_paste_text": "",
        "health_result": None,
        "include_recs": True,
        "req_weight": 70,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar() -> tuple[bool, int]:
    """Render sidebar with server health, settings, and SQLite history."""
    with st.sidebar:
        st.markdown("### Server & AI Status")
        configured = is_api_configured()
        if configured:
            st.markdown(
                '<div class="status-pill status-ok">● API Key Configured</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-pill status-bad">● API Key Missing</div>',
                unsafe_allow_html=True,
            )
            st.caption("Add `GEMINI_API_KEY` to `.env` to enable analysis.")

        st.caption(f"Model: `{MODEL_NAME}`")

        if st.button("Test Server Connection", width="stretch"):
            with st.spinner("Pinging Gemini server..."):
                ok, msg, latency = check_api_health()
                st.session_state["health_result"] = (ok, msg, latency)

        if st.session_state["health_result"] is not None:
            ok, msg, latency = st.session_state["health_result"]
            latency_text = f" ({latency:.0f} ms)" if latency is not None else ""
            if ok:
                st.success(f"{msg}{latency_text}")
            else:
                st.error(f"{msg}{latency_text}")

        st.divider()

        st.markdown("### Analysis Settings")
        include_recs = st.toggle(
            "Generate AI Career Coach",
            value=st.session_state["include_recs"],
            help="Creates skill gap insights, learning roadmap, resume tips, and interview questions.",
        )
        st.session_state["include_recs"] = include_recs

        req_weight = st.slider(
            "Required Skills Weight (%)",
            min_value=50,
            max_value=90,
            value=st.session_state["req_weight"],
            step=5,
            help="Remaining percentage is assigned to preferred skills when both exist.",
        )
        st.session_state["req_weight"] = req_weight
        st.caption(f"Weighting: **{req_weight}%** required / **{100 - req_weight}%** preferred")

        st.divider()

        st.markdown("### Recent History")
        history = list_analyses(limit=15)
        if not history:
            st.caption("No saved analyses yet. Run your first match to build history.")
        else:
            for item in history:
                score = item["match_score"]
                title = item["job_title"] or "Untitled Role"
                short_title = title if len(title) <= 24 else f"{title[:22]}…"
                with st.container(border=True):
                    c1, c2 = st.columns([3, 1])
                    with c1:
                        st.markdown(f"**{short_title}**")
                        st.caption(f"{item['created_at']} · {item['resume_name']}")
                    with c2:
                        color = get_score_color(score)
                        st.markdown(
                            f"<div style='text-align:right;font-weight:800;color:{color};font-size:1rem;'>{score:.0f}%</div>",
                            unsafe_allow_html=True,
                        )

                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Open", key=f"open_{item['id']}", width="stretch"):
                            record = get_analysis(item["id"])
                            if record:
                                st.session_state["analysis"] = record
                                st.session_state["analysis_id"] = record["id"]
                                st.rerun()
                    with b2:
                        if st.button("Delete", key=f"del_{item['id']}", width="stretch"):
                            delete_analysis(item["id"])
                            if st.session_state.get("analysis_id") == item["id"]:
                                st.session_state["analysis"] = None
                                st.session_state["analysis_id"] = None
                            st.rerun()

        st.divider()
        st.caption(
            "Tip: Use text-based PDFs (not scanned images) and paste the full job description for the most accurate results."
        )

    return include_recs, req_weight


def render_results(analysis: dict[str, Any]) -> None:
    """Render the full tabbed analysis dashboard."""
    profile = analysis["profile"]
    req = analysis["requirements"]
    res = analysis["match_result"]
    recs = analysis.get("recommendations")

    req_skills = req.get("required_skills", [])
    pref_skills = req.get("preferred_skills", [])
    matched_req = res.get("matched_required_skills", [])
    missing_req = res.get("missing_required_skills", [])
    matched_pref = res.get("matched_preferred_skills", [])
    missing_pref = res.get("missing_preferred_skills", [])

    req_total = len(matched_req) + len(missing_req)
    pref_total = len(matched_pref) + len(missing_pref)
    score = float(res.get("match_score", 0.0))
    label = res.get("match_label") or get_match_label(score)

    st.divider()
    header_col, action_col = st.columns([4, 1])
    with header_col:
        st.markdown(f"## Results: {req.get('job_title') or 'Target Role'}")
        st.caption(
            f"Resume: **{analysis.get('resume_name', 'Resume')}** · "
            f"Analyzed: {analysis.get('created_at', 'Just now')}"
        )
    with action_col:
        if st.button("Clear Results", width="stretch"):
            st.session_state["analysis"] = None
            st.session_state["analysis_id"] = None
            st.rerun()

    tab_overview, tab_skills, tab_coach, tab_profile, tab_export = st.tabs([
        "Overview",
        "Skills Breakdown",
        "Career Coach",
        "Candidate Profile",
        "Export Report",
    ])

    # ---- TAB 1: Overview ----
    with tab_overview:
        left, right = st.columns([1, 2.3], gap="medium")
        with left:
            render_score_gauge(score, label)
        with right:
            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Required Matched</div>
                        <div class="kpi-value">{len(matched_req)}<span style="font-size:1rem;color:#64748B;">/{req_total}</span></div>
                        <div class="kpi-sub">{res.get('required_score', 0):.0f}% coverage</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Preferred Matched</div>
                        <div class="kpi-value">{len(matched_pref)}<span style="font-size:1rem;color:#64748B;">/{pref_total}</span></div>
                        <div class="kpi-sub">{res.get('preferred_score', 0):.0f}% coverage</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Missing Required</div>
                        <div class="kpi-value" style="color:{'#EF4444' if missing_req else '#10B981'};">{len(missing_req)}</div>
                        <div class="kpi-sub">{'Priority gaps to address' if missing_req else 'All required skills met!'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("**Skill Coverage Breakdown**")
                render_coverage_chart(res, req_total, pref_total)

        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
        edu_text = ", ".join(req.get("education_requirements", [])) or "Not explicitly specified"
        exp_text = req.get("required_experience") or "Not explicitly specified"
        req_w = res.get("required_weight", 70)
        pref_w = res.get("preferred_weight", 30)

        st.markdown(
            f"""
            <div class="surface-card">
                <div class="card-title">Job Requirements Snapshot</div>
                <div class="meta-strip">
                    <span class="meta-chip">Title: {html.escape(req.get('job_title') or 'Untitled Role')}</span>
                    <span class="meta-chip">Experience: {html.escape(exp_text)}</span>
                    <span class="meta-chip">Scoring Weights: {req_w:.0f}% Required / {pref_w:.0f}% Preferred</span>
                </div>
                <div class="card-caption"><strong>Education:</strong> {html.escape(edu_text)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- TAB 2: Skills Breakdown ----
    with tab_skills:
        skill_filter = st.text_input(
            "Filter skills",
            placeholder="Type a skill name (e.g., Docker, Python, AWS)...",
            key="skill_filter_input",
        ).strip().lower()

        def apply_filter(items: list[str]) -> list[str]:
            if not skill_filter:
                return items
            return [s for s in items if skill_filter in s.lower()]

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown(f"#### Required — Matched ({len(matched_req)})")
                render_badges(apply_filter(matched_req), "badge-matched", "No matching required skills found.")

        with c2:
            with st.container(border=True):
                st.markdown(f"#### Required — Missing ({len(missing_req)})")
                render_badges(apply_filter(missing_req), "badge-missing", "Great work — no missing required skills!")

        c3, c4 = st.columns(2, gap="medium")
        with c3:
            with st.container(border=True):
                st.markdown(f"#### Preferred — Matched ({len(matched_pref)})")
                render_badges(apply_filter(matched_pref), "badge-pref-match", "No matched preferred skills.")

        with c4:
            with st.container(border=True):
                st.markdown(f"#### Preferred — Missing ({len(missing_pref)})")
                render_badges(apply_filter(missing_pref), "badge-pref-miss", "No missing preferred skills.")

        if missing_req or missing_pref:
            with st.expander("Copy missing skills checklist"):
                combined = missing_req + missing_pref
                st.code(", ".join(combined), language="text")

    # ---- TAB 3: Career Coach ----
    with tab_coach:
        if not recs:
            st.info(
                "AI Career Coach insights haven't been generated for this analysis yet."
            )
            if st.button("Generate Career Coach & Roadmap", type="primary"):
                if not is_api_configured():
                    st.error("GEMINI_API_KEY is missing. Configure .env first.")
                else:
                    with st.spinner("Generating personalized career guidance..."):
                        rec_obj, rec_err = generate_recommendations(
                            CandidateProfile.model_validate(profile),
                            JobRequirements.model_validate(req),
                            res,
                        )
                    if rec_err or rec_obj is None:
                        st.error(rec_err or "Failed to generate recommendations.")
                    else:
                        recs_dict = rec_obj.model_dump()
                        analysis["recommendations"] = recs_dict
                        st.session_state["analysis"] = analysis
                        if st.session_state.get("analysis_id"):
                            update_analysis_recommendations(
                                st.session_state["analysis_id"], recs_dict
                            )
                        st.rerun()
        else:
            top_l, top_r = st.columns(2, gap="medium")
            with top_l:
                st.markdown("#### Candidate Strengths")
                render_insight_list(
                    recs.get("candidate_strengths", []),
                    "strength",
                    "No strengths returned.",
                )
            with top_r:
                st.markdown("#### Priority Skill Gaps")
                render_insight_list(
                    recs.get("skill_gap_analysis", []),
                    "gap",
                    "No major skill gaps identified.",
                )

            st.markdown("#### Step-by-Step Learning Roadmap")
            render_insight_list(
                recs.get("learning_roadmap", []),
                "roadmap",
                "No learning roadmap steps returned.",
            )

            bot_l, bot_r = st.columns(2, gap="medium")
            with bot_l:
                st.markdown("#### Resume Improvements")
                render_insight_list(
                    recs.get("resume_improvements", []),
                    "resume",
                    "No resume improvement tips returned.",
                )
            with bot_r:
                st.markdown("#### Technical Interview Prep")
                render_insight_list(
                    recs.get("interview_questions", []),
                    "interview",
                    "No interview questions generated.",
                )

            if st.button("Regenerate Recommendations"):
                if not is_api_configured():
                    st.error("GEMINI_API_KEY is missing. Configure .env first.")
                else:
                    with st.spinner("Refreshing AI career insights..."):
                        rec_obj, rec_err = generate_recommendations(
                            CandidateProfile.model_validate(profile),
                            JobRequirements.model_validate(req),
                            res,
                        )
                    if rec_err or rec_obj is None:
                        st.error(rec_err or "Failed to regenerate recommendations.")
                    else:
                        recs_dict = rec_obj.model_dump()
                        analysis["recommendations"] = recs_dict
                        st.session_state["analysis"] = analysis
                        if st.session_state.get("analysis_id"):
                            update_analysis_recommendations(
                                st.session_state["analysis_id"], recs_dict
                            )
                        st.rerun()

    # ---- TAB 4: Candidate Profile ----
    with tab_profile:
        st.markdown(
            f"""
            <div class="surface-card">
                <div class="card-title">Professional Summary</div>
                <p style="margin:0.3rem 0 0 0;color:#334155;line-height:1.55;">
                    {html.escape(profile.get('professional_summary') or 'No summary extracted from resume.')}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(f"#### Extracted Skills ({len(profile.get('skills', []))})")
            render_badges(profile.get("skills", []), "badge-neutral", "No skills detected.")

        p1, p2 = st.columns(2, gap="medium")
        with p1:
            with st.container(border=True):
                st.markdown("#### Experience")
                exp_items = profile.get("experience", [])
                if exp_items:
                    for item in exp_items:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No work experience listed.")

            with st.container(border=True):
                st.markdown("#### Education")
                edu_items = profile.get("education", [])
                if edu_items:
                    for item in edu_items:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No education details listed.")

        with p2:
            with st.container(border=True):
                st.markdown("#### Projects")
                proj_items = profile.get("projects", [])
                if proj_items:
                    for item in proj_items:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No projects listed.")

            with st.container(border=True):
                st.markdown("#### Certifications")
                cert_items = profile.get("certifications", [])
                if cert_items:
                    for item in cert_items:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No certifications listed.")

    # ---- TAB 5: Export Report ----
    with tab_export:
        report_md = build_markdown_report(analysis)
        report_json = json.dumps(analysis, indent=2)
        safe_role = "".join(
            ch if ch.isalnum() else "_" for ch in (req.get("job_title") or "role").lower()
        ).strip("_") or "role"

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                label="Download Markdown Report (.md)",
                data=report_md,
                file_name=f"resume_match_{safe_role}.md",
                mime="text/markdown",
                type="primary",
                width="stretch",
            )
        with d2:
            st.download_button(
                label="Download Raw Analysis (.json)",
                data=report_json,
                file_name=f"resume_match_{safe_role}.json",
                mime="application/json",
                width="stretch",
            )

        with st.expander("Preview Markdown Report", expanded=True):
            st.markdown(report_md)


def main() -> None:
    st.set_page_config(
        page_title="AI Resume Intelligence",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_db()
    ensure_session_defaults()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    include_recs, req_weight = render_sidebar()

    # Hero banner
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Powered by Gemini AI</div>
            <h1 class="hero-title">AI Resume Intelligence & Job Matcher</h1>
            <p class="hero-subtitle">
                Upload your resume and compare it against any job description to get an instant weighted match score,
                pinpoint missing skills, and receive a personalized career roadmap and interview prep guide.
            </p>
            <div class="hero-steps">
                <span class="hero-step">1. Upload or Paste Resume</span>
                <span class="hero-step">2. Add Job Description</span>
                <span class="hero-step">3. Review Match & AI Roadmap</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_api_configured():
        st.warning(
            "**Gemini API key not detected.** Create a `.env` file in the project root with "
            "`GEMINI_API_KEY=your_key_here` and restart the app."
        )

    # Demo action strip
    demo_col, info_col = st.columns([1.4, 3.6])
    with demo_col:
        if st.button("Load Sample Resume & JD", width="stretch"):
            st.session_state["resume_paste_text"] = SAMPLE_RESUME_TEXT
            st.session_state["jd_text"] = SAMPLE_JOB_DESCRIPTION
            st.toast("Sample resume & job description loaded! Click Analyze Job Match.", icon="✨")
    with info_col:
        st.caption(
            "Don't have a PDF handy? Click **Load Sample Resume & JD** to test the full pipeline immediately."
        )

    # Input workspace
    resume_col, jd_col = st.columns(2, gap="large")

    resume_text: Optional[str] = None
    resume_name = "Pasted Resume"
    resume_meta: Optional[dict[str, Any]] = None

    with resume_col:
        with st.container(border=True):
            st.markdown("### 1. Your Resume")
            input_tab_upload, input_tab_paste = st.tabs(["Upload File (PDF / TXT)", "Paste Text"])

            with input_tab_upload:
                uploaded_file = st.file_uploader(
                    "Drop your resume PDF or TXT file",
                    type=["pdf", "txt"],
                    label_visibility="collapsed",
                )
                if uploaded_file is not None:
                    meta, parse_error = extract_resume_with_meta(uploaded_file)
                    if parse_error:
                        st.error(parse_error)
                    elif meta:
                        resume_meta = meta
                        resume_text = meta["text"]
                        resume_name = meta["filename"]
                        st.markdown(
                            f"""
                            <div class="meta-strip">
                                <span class="meta-chip">{html.escape(resume_name)}</span>
                                <span class="meta-chip">{meta['pages']} page(s)</span>
                                <span class="meta-chip">{meta['words']:,} words</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        with st.expander("Preview extracted text"):
                            st.text_area(
                                "Extracted content",
                                value=resume_text,
                                height=160,
                                disabled=True,
                                label_visibility="collapsed",
                            )

            with input_tab_paste:
                pasted_resume = st.text_area(
                    "Paste your resume content",
                    key="resume_paste_text",
                    height=225,
                    placeholder="Paste plain text from your resume here...",
                    label_visibility="collapsed",
                )
                if pasted_resume.strip() and not resume_text:
                    resume_text = pasted_resume.strip()
                    resume_name = "Pasted Resume"
                    word_count = len(resume_text.split())
                    st.caption(f"{word_count:,} words ready for analysis")
                elif pasted_resume.strip() and resume_text:
                    st.caption("Using uploaded file. Clear the upload above to analyze pasted text instead.")

    with jd_col:
        with st.container(border=True):
            st.markdown("### 2. Target Job Description")
            job_description = st.text_area(
                "Paste the complete job description",
                key="jd_text",
                height=268,
                placeholder="Paste the job title, required skills, preferred skills, experience, and qualifications here...",
                label_visibility="collapsed",
            )
            jd_words = len(job_description.split()) if job_description.strip() else 0
            st.caption(
                f"{jd_words:,} words entered"
                + (" · looks detailed!" if jd_words >= 40 else " · include skills & requirements for best accuracy.")
            )

    # Primary CTA
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    analyze_clicked = st.button(
        "Analyze Job Match",
        type="primary",
        width="stretch",
        disabled=not is_api_configured(),
    )

    if analyze_clicked:
        if not resume_text:
            st.warning("Please upload a resume PDF/TXT file or paste your resume text.")
        elif not job_description.strip():
            st.warning("Please paste a target job description.")
        else:
            start_all = time.perf_counter()
            with st.status("Running AI Resume Intelligence pipeline...", expanded=True) as status:
                def notify_retry(attempt: int, max_retries: int, wait_s: int) -> None:
                    st.write(f"Server busy — retrying ({attempt}/{max_retries - 1}) in {wait_s}s...")

                # Step 1: Analyze resume
                st.write("Analyzing resume content with Gemini...")
                profile, err = analyze_resume(resume_text, on_retry=notify_retry)
                if err or profile is None:
                    status.update(label="Resume analysis failed", state="error", expanded=True)
                    st.error(err or "Unable to analyze resume.")
                    return

                # Step 2: Analyze job description
                st.write("Extracting structured job requirements...")
                requirements, err = extract_job_requirements(
                    job_description, on_retry=notify_retry
                )
                if err or requirements is None:
                    status.update(label="Job description analysis failed", state="error", expanded=True)
                    st.error(err or "Unable to analyze job description.")
                    return

                # Step 3: Skill match scoring
                st.write("Calculating weighted skill match score...")
                match_result = calculate_skill_match(
                    profile.skills,
                    requirements,
                    required_weight=float(req_weight),
                )

                # Step 4: Optional AI Career Coach recommendations
                recommendations_dict: Optional[dict[str, Any]] = None
                if include_recs:
                    st.write("Generating personalized career roadmap & interview prep...")
                    rec_obj, rec_err = generate_recommendations(
                        profile,
                        requirements,
                        match_result,
                        on_retry=notify_retry,
                    )
                    if rec_err or rec_obj is None:
                        st.warning(
                            f"Core match succeeded, but Career Coach returned an error: {rec_err}"
                        )
                    else:
                        recommendations_dict = rec_obj.model_dump()

                # Step 5: Persist to SQLite history
                record_id = save_analysis(
                    resume_name=resume_name,
                    profile_dict=profile.model_dump(),
                    requirements_dict=requirements.model_dump(),
                    match_result=match_result,
                    recommendations_dict=recommendations_dict,
                )

                saved_record = get_analysis(record_id)
                st.session_state["analysis"] = saved_record
                st.session_state["analysis_id"] = record_id

                elapsed = time.perf_counter() - start_all
                status.update(
                    label=f"Analysis complete in {elapsed:.1f}s — {match_result['match_score']:.0f}% match!",
                    state="complete",
                    expanded=False,
                )

            st.rerun()

    # Render active results dashboard
    if st.session_state.get("analysis") is not None:
        render_results(st.session_state["analysis"])


if __name__ == "__main__":
    main()
