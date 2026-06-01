import streamlit as st
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import tempfile
import os
from pypdf import PdfReader

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(
    page_title="AI Resume ATS Analyzer",
    layout="wide"
)

st.title("📄 AI Resume ATS Analyzer")

st.markdown(
    "Upload your resume and compare it against a job description using RAG + Gemini."
)

# --------------------------------
# GEMINI API
# --------------------------------

try:

    genai.configure(
        api_key=st.secrets["GEMINI_API_KEY"]
    )

    st.sidebar.success("✅ Gemini API Connected")

except Exception:

    st.error("❌ Gemini API Key not found")

    st.stop()

# --------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------

@st.cache_resource
def load_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

model = load_model()

# --------------------------------
# PDF UPLOAD
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload Resume PDF",
    type="pdf"
)

# --------------------------------
# JOB DESCRIPTION INPUT
# --------------------------------

job_description = st.text_area(
    "Paste Job Description",
    height=250
)

# --------------------------------
# PROCESSING
# --------------------------------

if uploaded_file and job_description:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp:

        tmp.write(uploaded_file.read())

        tmp_path = tmp.name

    try:

        # ----------------------------
        # EXTRACT PDF TEXT
        # ----------------------------

        with st.spinner("Extracting resume text..."):

            reader = PdfReader(tmp_path)

            resume_text = ""

            for page in reader.pages:

                text = page.extract_text()

                if text:

                    resume_text += text + "\n"

        # ----------------------------
        # CHUNKING
        # ----------------------------

        def chunk_text(
            text,
            chunk_size=500,
            overlap=50
        ):

            chunks = []

            start = 0

            while start < len(text):

                end = start + chunk_size

                chunks.append(
                    text[start:end]
                )

                start += (
                    chunk_size - overlap
                )

            return chunks

        chunks = chunk_text(resume_text)

        # ----------------------------
        # EMBEDDINGS
        # ----------------------------

        with st.spinner(
            "Creating embeddings..."
        ):

            embeddings = model.encode(
                chunks,
                normalize_embeddings=True
            ).astype("float32")

        # ----------------------------
        # FAISS INDEX
        # ----------------------------

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(
            dimension
        )

        index.add(embeddings)

        # ----------------------------
        # JOB EMBEDDING
        # ----------------------------

        job_embedding = model.encode(
            [job_description],
            normalize_embeddings=True
        ).astype("float32")

        # ----------------------------
        # SEARCH
        # ----------------------------

        scores, indices = index.search(
            job_embedding,
            k=4
        )

        retrieved_context = ""

        for idx in indices[0]:

            retrieved_context += (
                chunks[idx] + "\n\n"
            )

        # ----------------------------
        # PROMPT
        # ----------------------------

        prompt = f"""
You are an advanced ATS Resume Analyzer.

Analyze the resume against the job description.

Resume:
{retrieved_context}

Job Description:
{job_description}

Give:

1. ATS Match Score out of 100
2. Missing Skills
3. Strong Skills
4. Resume Improvement Suggestions
5. Recommended Projects
6. Interview Questions
7. Final Hiring Recommendation
"""

        # ----------------------------
        # GEMINI RESPONSE
        # ----------------------------

        llm = genai.GenerativeModel(
            "gemini-2.5-flash-lite"
        )

        with st.spinner(
            "Analyzing Resume..."
        ):

            response = llm.generate_content(
                prompt
            )

        # ----------------------------
        # OUTPUT
        # ----------------------------

        st.success(
            "✅ Analysis Complete"
        )

        st.markdown(response.text)

    finally:

        os.unlink(tmp_path)