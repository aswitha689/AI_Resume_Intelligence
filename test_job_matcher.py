
import streamlit as st

from modules.resume_parser import extract_resume_text
from modules.llm_engine import analyze_resume
from modules.job_matcher import (
    extract_job_requirements,
    calculate_skill_match
)


# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="AI Resume & Job Matcher",
    page_icon="📄",
    layout="wide"
)

st.title("AI Resume Intelligence & Job Matching Assistant")

st.write(
    "Upload your resume and enter a job description "
    "to analyze your compatibility with the role."
)

st.divider()


# --------------------------------
# 2. User Inputs
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload Your Resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area(
    "Paste Job Description",
    height=250,
    placeholder="Paste the complete job description here..."
)


# --------------------------------
# 3. Analyze Button
# --------------------------------

if st.button(
    "Analyze Job Match",
    type="primary",
    use_container_width=True
):

    # Validate inputs

    if uploaded_file is None:

        st.warning("Please upload your resume PDF.")

    elif not job_description.strip():

        st.warning("Please enter a job description.")

    else:

        # --------------------------------
        # 4. Resume Text Extraction
        # --------------------------------

        with st.spinner("Extracting resume content..."):

            resume_text, error = extract_resume_text(
                uploaded_file
            )

        if error:

            st.error(error)

        else:

            st.success("Resume extracted successfully!")

            # --------------------------------
            # 5. Resume Analysis using Gemini
            # --------------------------------

            with st.spinner(
                "Gemini is analyzing your resume. Please wait..."
            ):

                profile, error = analyze_resume(
                    resume_text
                )

            if error:

                st.error(error)

                st.info(
                    "Resume analysis failed. "
                    "Check your Gemini API availability and quota."
                )

            else:

                st.success("Resume analysis completed!")

                # --------------------------------
                # 6. Job Description Analysis
                # --------------------------------

                with st.spinner(
                    "Gemini is analyzing the job description..."
                ):

                    requirements, error = extract_job_requirements(
                        job_description
                    )

                if error:

                    st.error(error)

                    st.info(
                        "Job description analysis failed. "
                        "Please check your API limits and try again later."
                    )

                else:

                    st.success(
                        "Job description analysis completed!"
                    )

                    # --------------------------------
                    # 7. Calculate Skill Match
                    # --------------------------------

                    result = calculate_skill_match(
                        profile.skills,
                        requirements
                    )

                    # --------------------------------
                    # 8. Display Job Information
                    # --------------------------------

                    st.divider()

                    st.header("Job Information")

                    st.write(
                        "**Job Title:**",
                        requirements.job_title
                    )

                    st.write(
                        "**Required Experience:**",
                        requirements.required_experience
                    )

                    st.write(
                        "**Education Requirements:**",
                        requirements.education_requirements
                    )

                    # --------------------------------
                    # 9. Display Match Score
                    # --------------------------------

                    st.divider()

                    st.header("Resume Match Analysis")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.metric(
                            label="Skill Match Score",
                            value=f"{result['match_score']}%"
                        )

                    with col2:

                        st.metric(
                            label="Matched Required Skills",
                            value=(
                                f"{len(result['matched_required_skills'])}"
                                f"/{len(requirements.required_skills)}"
                            )
                        )

                    st.progress(
                        result["match_score"] / 100
                    )

                    st.caption(
                        "Score based on weighted skill overlap: "
                        "70% required skills and 30% preferred skills "
                        "when both categories are available."
                    )

                    # --------------------------------
                    # 10. Required Skills
                    # --------------------------------

                    st.divider()

                    st.header("Required Skills Analysis")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.subheader("✅ Matched Skills")

                        if result["matched_required_skills"]:

                            for skill in result[
                                "matched_required_skills"
                            ]:

                                st.success(skill)

                        else:

                            st.info("No matched required skills.")

                    with col2:

                        st.subheader("❌ Missing Skills")

                        if result["missing_required_skills"]:

                            for skill in result[
                                "missing_required_skills"
                            ]:

                                st.error(skill)

                        else:

                            st.success("No missing required skills!")

                    # --------------------------------
                    # 11. Preferred Skills
                    # --------------------------------

                    st.divider()

                    st.header("Preferred Skills Analysis")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.subheader("Matched Preferred Skills")

                        st.write(
                            result["matched_preferred_skills"]
                        )

                    with col2:

                        st.subheader("Missing Preferred Skills")

                        st.write(
                            result["missing_preferred_skills"]
                        )

                    # --------------------------------
                    # 12. Candidate Resume Information
                    # --------------------------------

                    st.divider()

                    st.header("Candidate Resume Profile")

                    with st.expander(
                        "View Extracted Resume Information"
                    ):

                        st.subheader("Professional Summary")

                        st.write(
                            profile.professional_summary
                        )

                        st.subheader("Skills")

                        st.write(profile.skills)

                        st.subheader("Education")

                        st.write(profile.education)

                        st.subheader("Experience")

                        st.write(profile.experience)

                        st.subheader("Projects")

                        st.write(profile.projects)

                        st.subheader("Certifications")

                        st.write(profile.certifications)

                    # --------------------------------
                    # 13. Final Result
                    # --------------------------------

                    st.divider()

                    st.success(
                        "Resume and job description analysis "
                        "completed successfully!"
                    )
