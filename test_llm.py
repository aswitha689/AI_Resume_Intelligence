
import streamlit as st

from modules.resume_parser import extract_resume_text
from modules.llm_engine import analyze_resume

st.set_page_config(
    page_title="Resume Intelligence - LLM Test",
    layout="wide"
)

st.title("AI Resume Intelligence")
st.write("Test your Gemini-powered resume analyzer.")

uploaded_file = st.file_uploader(
    "Upload your resume PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Analyze Resume"):

        with st.spinner("Extracting resume content..."):

            resume_text, error = extract_resume_text(uploaded_file)

        if error:
            st.error(error)

        else:
            st.success("Resume extracted successfully!")

            with st.spinner("Gemini is analyzing your resume..."):

                profile, error = analyze_resume(resume_text)

            if error:
                st.error(error)

            else:
                st.success("LLM analysis completed!")

                st.subheader("Professional Summary")
                st.write(profile.professional_summary)

                st.subheader("Technical and Professional Skills")
                st.write(profile.skills)

                st.subheader("Education")
                st.write(profile.education)

                st.subheader("Experience")
                st.write(profile.experience)

                st.subheader("Projects")
                st.write(profile.projects)

                st.subheader("Certifications")
                st.write(profile.certifications)
