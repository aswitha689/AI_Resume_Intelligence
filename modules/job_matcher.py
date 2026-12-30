import re
from typing import Callable, Optional

from pydantic import BaseModel, Field

from modules.llm_engine import (
    MODEL_NAME,
    format_api_error,
    generate_with_retry,
)


# Canonical alias map for common tech skill abbreviations and formatting variants
SKILL_ALIASES = {
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "py": "python",
    "python 3": "python",
    "python3": "python",
    "node": "node.js",
    "nodejs": "node.js",
    "node js": "node.js",
    "react.js": "react",
    "reactjs": "react",
    "react js": "react",
    "next.js": "nextjs",
    "next js": "nextjs",
    "vue.js": "vue",
    "vuejs": "vue",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "aws": "amazon web services",
    "gcp": "google cloud platform",
    "google cloud": "google cloud platform",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "rest api": "rest apis",
    "restful api": "rest apis",
    "restful apis": "rest apis",
    "rest": "rest apis",
    "ci / cd": "ci/cd",
    "cicd": "ci/cd",
    "ci-cd": "ci/cd",
    "golang": "go",
    "tf": "tensorflow",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "powerbi": "power bi",
    "html5": "html",
    "css3": "css",
    "c sharp": "c#",
    "csharp": "c#",
    "cpp": "c++",
    "oop": "object-oriented programming",
    "github actions": "ci/cd",
}


# Define job requirements structure
class JobRequirements(BaseModel):
    job_title: str = Field(
        description="Job title mentioned in the description"
    )
    required_skills: list[str] = Field(
        description="Essential technical and professional skills"
    )
    preferred_skills: list[str] = Field(
        description="Additional desirable skills"
    )
    required_experience: str = Field(
        description="Required work experience"
    )
    education_requirements: list[str] = Field(
        description="Required educational qualifications"
    )


def extract_job_requirements(
    job_description: str,
    on_retry: Optional[Callable[[int, int, int], None]] = None,
) -> tuple[Optional[JobRequirements], Optional[str]]:
    """Extract structured requirements from a job description using Gemini."""
    if not job_description or not job_description.strip():
        return None, "Job description is empty. Please paste a job description."

    prompt = f"""
    You are an expert technical recruiter.

    Analyze the following job description and extract:

    1. Job title
    2. Required skills (essential technical and professional skills)
    3. Preferred skills (nice-to-have / bonus skills)
    4. Required experience
    5. Educational qualifications

    Instructions:
    - Separate essential and preferred skills accurately.
    - Extract only requirements mentioned in the description.
    - Keep skill names concise and canonical (e.g., "Python", "Docker", "PostgreSQL").
    - Do not invent requirements.
    - If information is unavailable, return empty strings or empty lists.
    - Avoid duplicate skills across or within lists.

    JOB DESCRIPTION:

    {job_description}
    """

    try:
        response = generate_with_retry(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": JobRequirements.model_json_schema(),
                "temperature": 0.2,
            },
            on_retry=on_retry,
        )

        requirements = JobRequirements.model_validate_json(response.text)
        return requirements, None

    except Exception as error:
        return None, f"Job description analysis error: {format_api_error(error)}"


def normalize_skill(skill: str) -> str:
    """Normalize a skill name and map common tech aliases to a canonical form."""
    cleaned = re.sub(r"\s+", " ", skill.lower().strip())
    # Strip trailing parenthetical qualifiers like "AWS (EC2, S3)"
    cleaned_no_parens = re.sub(r"\s*\([^)]*\)\s*", "", cleaned).strip()
    candidate = cleaned_no_parens or cleaned
    return SKILL_ALIASES.get(candidate, candidate)


def _dedupe_skills(skills: list[str]) -> list[str]:
    """Deduplicate skill names while preserving original display casing."""
    seen: set[str] = set()
    unique: list[str] = []
    for skill in skills:
        norm = normalize_skill(skill)
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(skill.strip())
    return unique


def get_match_label(score: float) -> str:
    """Return a human-readable fit rating based on match score."""
    if score >= 80:
        return "Strong Match"
    if score >= 60:
        return "Good Match"
    if score >= 40:
        return "Moderate Match"
    return "Needs Upskilling"


def calculate_skill_match(
    candidate_skills: list[str],
    requirements: JobRequirements,
    required_weight: float = 70.0,
) -> dict:
    """Calculate weighted skill overlap between candidate skills and job requirements."""
    candidate_set = {
        normalize_skill(skill) for skill in candidate_skills if skill.strip()
    }

    required_skills = _dedupe_skills(requirements.required_skills)
    preferred_skills = _dedupe_skills(requirements.preferred_skills)

    # Ensure preferred skills don't duplicate required skills
    required_norms = {normalize_skill(s) for s in required_skills}
    preferred_skills = [
        s for s in preferred_skills if normalize_skill(s) not in required_norms
    ]

    matched_required = [
        skill for skill in required_skills
        if normalize_skill(skill) in candidate_set
    ]
    missing_required = [
        skill for skill in required_skills
        if normalize_skill(skill) not in candidate_set
    ]

    matched_preferred = [
        skill for skill in preferred_skills
        if normalize_skill(skill) in candidate_set
    ]
    missing_preferred = [
        skill for skill in preferred_skills
        if normalize_skill(skill) not in candidate_set
    ]

    req_pct = (
        (len(matched_required) / len(required_skills)) * 100
        if required_skills
        else 0.0
    )
    pref_pct = (
        (len(matched_preferred) / len(preferred_skills)) * 100
        if preferred_skills
        else 0.0
    )

    preferred_weight = max(0.0, 100.0 - required_weight)

    if required_skills and preferred_skills:
        eff_req_w = required_weight
        eff_pref_w = preferred_weight
        score = (req_pct * (eff_req_w / 100.0)) + (pref_pct * (eff_pref_w / 100.0))
    elif required_skills:
        eff_req_w = 100.0
        eff_pref_w = 0.0
        score = req_pct
    elif preferred_skills:
        eff_req_w = 0.0
        eff_pref_w = 100.0
        score = pref_pct
    else:
        eff_req_w = 0.0
        eff_pref_w = 0.0
        score = 0.0

    rounded_score = round(score, 1)

    return {
        "match_score": rounded_score,
        "match_label": get_match_label(rounded_score),
        "required_score": round(req_pct, 1),
        "preferred_score": round(pref_pct, 1),
        "required_weight": round(eff_req_w, 1),
        "preferred_weight": round(eff_pref_w, 1),
        "total_jd_skills": len(required_skills) + len(preferred_skills),
        "total_matched_skills": len(matched_required) + len(matched_preferred),
        "matched_required_skills": matched_required,
        "missing_required_skills": missing_required,
        "matched_preferred_skills": matched_preferred,
        "missing_preferred_skills": missing_preferred,
    }
