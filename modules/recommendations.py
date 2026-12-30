import json
from typing import Callable, Optional

from pydantic import BaseModel, Field

from modules.llm_engine import (
    MODEL_NAME,
    format_api_error,
    generate_with_retry,
)


# Define structured recommendation output
class CareerRecommendations(BaseModel):
    skill_gap_analysis: list[str] = Field(
        description="Explanation of missing skills and their importance"
    )
    learning_roadmap: list[str] = Field(
        description="Prioritized steps to learn missing skills"
    )
    resume_improvements: list[str] = Field(
        description="Suggestions to improve the candidate's resume"
    )
    candidate_strengths: list[str] = Field(
        description="Relevant strengths based on actual resume content"
    )
    interview_questions: list[str] = Field(
        description="Job-specific technical interview questions"
    )


def generate_recommendations(
    profile,
    requirements,
    match_result: dict,
    on_retry: Optional[Callable[[int, int, int], None]] = None,
) -> tuple[Optional[CareerRecommendations], Optional[str]]:
    """Generate personalized career recommendations and interview prep using Gemini."""
    prompt = f"""
    You are an expert AI career advisor and technical recruiter.

    Analyze the candidate's resume and job matching results.

    CANDIDATE PROFILE:
    {profile.model_dump_json(indent=2)}

    JOB REQUIREMENTS:
    {requirements.model_dump_json(indent=2)}

    MATCHING RESULTS:
    {json.dumps(match_result, indent=2)}

    Generate the following (aim for 4-6 crisp, high-value bullet items per section):

    1. SKILL GAP ANALYSIS:
       Explain why each missing required skill matters for this role.
       Prioritize missing required skills over preferred skills.

    2. LEARNING ROADMAP:
       Provide a practical, step-by-step learning sequence (start with Step 1, Step 2, etc.).
       Focus strictly on skills relevant to this particular job.

    3. RESUME IMPROVEMENTS:
       Suggest concrete ways to tailor and strengthen the resume for this role.
       Never invent projects, experience, or qualifications.

    4. CANDIDATE STRENGTHS:
       Identify relevant strengths supported strictly by the resume.
       Do not assume skills that are not demonstrated.

    5. INTERVIEW QUESTIONS:
       Generate relevant technical and conceptual questions tailored to this role's requirements.

    IMPORTANT:
    - Do not invent candidate qualifications.
    - Do not claim the candidate already has missing skills.
    - Keep recommendations specific, concise, and actionable.
    - Clearly distinguish required skills from preferred skills.
    - Do not guarantee employment or selection.

    Return the information in the requested structured format.
    """

    try:
        response = generate_with_retry(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": CareerRecommendations.model_json_schema(),
                "temperature": 0.3,
            },
            on_retry=on_retry,
        )

        recommendations = CareerRecommendations.model_validate_json(response.text)
        return recommendations, None

    except Exception as error:
        return None, f"Recommendation Error: {format_api_error(error)}"
