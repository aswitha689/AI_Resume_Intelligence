
import streamlit as st
from modules.resume_parser import extract_resume_text

st.title("Resume Parser - Testing")

uploaded_file = st.file_uploader(
    "Upload your resume",
    type=["pdf"]
)

if uploaded_file is not None:

    resume_text, error = extract_resume_text(uploaded_file)

    if error:
        st.error(error)

    else:
        st.success("Resume text extracted successfully!")

        st.subheader("Extracted Resume Content")

        st.text_area(
            "Resume Text",
            resume_text,
            height=400
        )

        st.write("Total Characters:", len(resume_text))
