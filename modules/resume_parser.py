import re
from typing import Any, Optional

import pymupdf


def _clean_text(text: str) -> str:
    """Normalize excessive blank lines while keeping readable structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_uploaded_bytes(uploaded_file: Any) -> tuple[bytes, str]:
    """Read raw bytes safely from a file-like upload or bytes object."""
    filename = getattr(uploaded_file, "name", "resume.pdf")

    if isinstance(uploaded_file, (bytes, bytearray)):
        return bytes(uploaded_file), filename

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    data = uploaded_file.read()

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if isinstance(data, str):
        return data.encode("utf-8"), filename

    return data, filename


def extract_resume_with_meta(
    uploaded_file: Any,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    Extract text and basic metadata from an uploaded PDF or TXT resume.
    Returns (metadata_dict, error_message).
    """
    try:
        raw_bytes, filename = _read_uploaded_bytes(uploaded_file)

        if not raw_bytes:
            return None, "The uploaded file is empty. Please upload a valid PDF or TXT file."

        lower_name = filename.lower()

        if lower_name.endswith(".txt"):
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = raw_bytes.decode("latin-1", errors="ignore")

            cleaned = _clean_text(text)
            if not cleaned:
                return None, "No readable text found in the uploaded text file."

            return {
                "text": cleaned,
                "pages": 1,
                "words": len(cleaned.split()),
                "chars": len(cleaned),
                "filename": filename,
            }, None

        document = None
        try:
            document = pymupdf.open(stream=raw_bytes, filetype="pdf")
            page_count = len(document)
            extracted_pages = []

            for page_number, page in enumerate(document, start=1):
                page_text = page.get_text("text")
                if page_text.strip():
                    extracted_pages.append(
                        f"--- Page {page_number} ---\n{page_text.strip()}"
                    )
        finally:
            if document is not None:
                document.close()

        resume_text = _clean_text("\n\n".join(extracted_pages))

        if not resume_text:
            return None, (
                "No readable text found in this PDF. It may be a scanned image — "
                "try exporting a text-based PDF or pasting your resume text directly."
            )

        return {
            "text": resume_text,
            "pages": page_count,
            "words": len(resume_text.split()),
            "chars": len(resume_text),
            "filename": filename,
        }, None

    except Exception as error:
        return None, f"Error reading resume file: {str(error)}"


def extract_resume_text(pdf_file: Any) -> tuple[Optional[str], Optional[str]]:
    """
    Extract plain text from an uploaded PDF or TXT resume.
    Preserved for backward compatibility with existing scripts.
    """
    meta, error = extract_resume_with_meta(pdf_file)
    if error or meta is None:
        return None, error
    return meta["text"], None
