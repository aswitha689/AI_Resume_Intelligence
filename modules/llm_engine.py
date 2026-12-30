import os
import time
from typing import Callable, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


# Load environment variables from project root .env
load_dotenv(override=False)

# Current recommended fast Gemini model (replaces deprecated gemini-2.5-flash)
MODEL_NAME = "gemini-3.5-flash-lite"
REQUEST_TIMEOUT_MS = 60_000  # 60 seconds

_client: Optional[genai.Client] = None
_client_api_key: Optional[str] = None

RETRYABLE_ERROR_TERMS = (
    "429",
    "500",
    "503",
    "504",
    "UNAVAILABLE",
    "INTERNAL",
    "RESOURCE_EXHAUSTED",
    "DEADLINE_EXCEEDED",
    "TIMEOUT",
    "TIMED OUT",
    "CONNECTION",
)


def get_api_key() -> Optional[str]:
    """Return the configured GEMINI_API_KEY, reloading .env if needed."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        load_dotenv(override=False)
        key = os.getenv("GEMINI_API_KEY")
    return key.strip() if key and key.strip() else None


def is_api_configured() -> bool:
    """Return True if a non-empty GEMINI_API_KEY is available."""
    return get_api_key() is not None


def get_client() -> genai.Client:
    """Lazily create and cache the Gemini API client."""
    global _client, _client_api_key

    api_key = get_api_key()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Add it to your .env file "
            "as GEMINI_API_KEY=your_api_key_here and restart the app."
        )

    if _client is None or _client_api_key != api_key:
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        )
        _client_api_key = api_key

    return _client


def __getattr__(name: str):
    """Provide lazy module-level `client` access for backward compatibility."""
    if name == "client":
        return get_client()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def format_api_error(error: Exception) -> str:
    """Convert raw Gemini SDK exceptions into clearer user-facing messages."""
    message = str(error)
    upper = message.upper()

    if "API_KEY" in upper and ("INVALID" in upper or "NOT FOUND" in upper or "NOT CONFIGURED" in upper):
        return (
            "Invalid or missing Gemini API key. Verify GEMINI_API_KEY in your .env file."
        )
    if "429" in upper or "RESOURCE_EXHAUSTED" in upper or "QUOTA" in upper:
        return (
            "Gemini API rate limit or quota reached. Please wait a moment and try again."
        )
    if "404" in upper or "NOT_FOUND" in upper:
        return f"Gemini model '{MODEL_NAME}' was not found or is unavailable: {message}"
    if "503" in upper or "UNAVAILABLE" in upper:
        return "Gemini service is temporarily unavailable. Please try again in a few seconds."
    if "504" in upper or "DEADLINE_EXCEEDED" in upper or "TIMEOUT" in upper or "TIMED OUT" in upper:
        return "The request to Gemini timed out. Please try again with a shorter document."
    return message


def check_api_health() -> tuple[bool, str, Optional[float]]:
    """Run a lightweight ping against the configured Gemini model."""
    if not is_api_configured():
        return False, "GEMINI_API_KEY is missing from .env", None

    start = time.perf_counter()
    try:
        response = get_client().models.generate_content(
            model=MODEL_NAME,
            contents="Reply with the single word: OK",
            config={"temperature": 0.0, "max_output_tokens": 8},
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        if not response.text:
            return False, "Gemini responded with empty output.", round(elapsed_ms, 1)
        return True, f"Connected to {MODEL_NAME}", round(elapsed_ms, 1)
    except Exception as error:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return False, format_api_error(error), round(elapsed_ms, 1)


# Define resume output structure
class CandidateProfile(BaseModel):
    professional_summary: str = Field(
        description="A brief summary of the candidate"
    )
    skills: list[str] = Field(
        description="Technical and professional skills"
    )
    education: list[str] = Field(
        description="Educational qualifications"
    )
    experience: list[str] = Field(
        description="Internships and work experience"
    )
    projects: list[str] = Field(
        description="Projects mentioned in the resume"
    )
    certifications: list[str] = Field(
        description="Certifications mentioned in the resume"
    )


def generate_with_retry(
    model: str,
    contents: str,
    config: dict,
    max_retries: int = 3,
    on_retry: Optional[Callable[[int, int, int], None]] = None,
):
    """Call Gemini generate_content with exponential backoff on transient errors."""
    api_client = get_client()

    for attempt in range(max_retries):
        try:
            response = api_client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            return response

        except Exception as error:
            error_message = str(error).upper()
            is_temporary = any(
                term in error_message for term in RETRYABLE_ERROR_TERMS
            )

            if is_temporary and attempt < max_retries - 1:
                wait_time = 2 ** (attempt + 1)
                if on_retry:
                    on_retry(attempt + 1, max_retries, wait_time)
                else:
                    print(
                        f"Gemini request failed ({type(error).__name__}). "
                        f"Retrying in {wait_time} seconds..."
                    )
                time.sleep(wait_time)
            else:
                raise error

    raise RuntimeError("Gemini request failed after multiple attempts.")


def analyze_resume(
    resume_text: str,
    on_retry: Optional[Callable[[int, int, int], None]] = None,
) -> tuple[Optional[CandidateProfile], Optional[str]]:
    """Extract structured candidate profile information from resume text."""
    if not resume_text or not resume_text.strip():
        return None, "Resume text is empty. Please upload or paste a valid resume."

    prompt = f"""
    You are an expert resume analysis assistant.

    Extract the following information from the resume.

    Instructions:
    1. Extract only explicitly mentioned information.
    2. Do not invent skills or experience.
    3. Return empty lists for missing information.
    4. Keep the summary concise (2-3 sentences max).
    5. Avoid duplicate skills.
    6. Include concrete technical tools, languages, frameworks, and professional skills explicitly listed in the resume (e.g., Skills section or directly demonstrated as core tools used by the candidate).
    7. Keep experience and project entries readable and concise.

    RESUME CONTENT:

    {resume_text}
    """

    try:
        response = generate_with_retry(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": CandidateProfile.model_json_schema(),
                "temperature": 0.2,
            },
            on_retry=on_retry,
        )

        profile = CandidateProfile.model_validate_json(response.text)
        return profile, None

    except Exception as error:
        return None, f"LLM Analysis Error: {format_api_error(error)}"
