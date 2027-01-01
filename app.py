
import os
import json
import re
import pandas as pd
import streamlit as st
import pymupdf as fitz

from dotenv import load_dotenv
from groq import Groq


# Load API key
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="HireWise AI",
    page_icon="📄",
    layout="wide"
)


# Connect to Groq
@st.cache_resource
def get_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Groq API key not found. Check your .env file.")

    return Groq(api_key=api_key)


# Extract text from PDF
def extract_resume_text(pdf_file):
    document = fitz.open(
        stream=pdf_file.getvalue(),
        filetype="pdf"
    )

    text = ""

    for page in document:
        text += page.get_text() + "\n"

    document.close()
    return text.strip()


# Analyse candidate resume
def analyse_resume(resume_text, job_description):

    client = get_client()

    prompt = f"""
You are HireWise AI, a recruitment assistance tool.

Analyse the resume against the job description.

RESUME:
{resume_text[:15000]}

JOB DESCRIPTION:
{job_description[:8000]}

Return ONLY valid JSON using this exact structure:

{{
    "candidate_name": "Name or Not stated",
    "email": "Email or Not stated",
    "phone": "Phone or Not stated",
    "skills": ["skill 1", "skill 2"],
    "education": ["qualification details"],
    "experience_summary": "Brief summary",
    "match_score": 0,
    "overall_alignment": "Brief explanation",
    "matched_requirements": [
        {{
            "requirement": "Required skill",
            "resume_evidence": "Evidence from resume"
        }}
    ],
    "gaps_or_unverified_requirements": [
        "Requirement without clear supporting evidence"
    ],
    "recruiter_summary": "Concise summary for recruiter"
}}

IMPORTANT RULES:
1. Evaluate only job-related qualifications and evidence.
2. Never infer information that is not in the resume.
3. Use Not stated for missing personal details.
4. Missing evidence does not prove a candidate lacks a skill.
5. Ignore protected personal characteristics.
6. Give a match score between 0 and 100 based on explicit evidence.
7. Explain the score using resume evidence.
8. Do not make automatic hiring or rejection decisions.
9. Return valid JSON only.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=1800
    )

    result = response.choices[0].message.content.strip()

    result = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        result
    ).strip()

    return json.loads(result)


# Generate personalised interview questions
def generate_interview_questions(candidate, job_description):

    client = get_client()

    candidate_context = {
        "skills": candidate.get("skills", []),
        "education": candidate.get("education", []),
        "experience": candidate.get("experience_summary", ""),
        "matched_requirements": candidate.get(
            "matched_requirements", []
        ),
        "gaps_or_unverified_requirements": candidate.get(
            "gaps_or_unverified_requirements", []
        )
    }

    prompt = f"""
You are HireWise AI, an intelligent recruitment assistant.

Generate 8 personalised interview questions for this candidate.

JOB DESCRIPTION:
{job_description[:8000]}

CANDIDATE PROFILE:
{json.dumps(candidate_context, indent=2)}

Instructions:
1. Generate questions relevant to the job description.
2. Ask about skills and experience mentioned in the resume.
3. Include questions that verify unverified requirements.
4. Include at least one practical, situation-based question.
5. Avoid protected personal characteristics.
6. Explain what the recruiter should look for in each answer.
7. Do not make assumptions about the candidate.

Return the questions in a clear numbered format.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.4,
        max_completion_tokens=1500
    )

    return response.choices[0].message.content.strip()


# Initialise saved results
if "screening_results" not in st.session_state:
    st.session_state.screening_results = []

if "interview_questions" not in st.session_state:
    st.session_state.interview_questions = {}


# Application interface
st.title("HireWise AI")
st.subheader("AI-Powered Recruitment Assistant")

st.write(
    "Analyse candidate resumes against job descriptions "
    "using artificial intelligence."
)

st.divider()


# Resume upload
st.header("1. Upload Candidate Resumes")

uploaded_files = st.file_uploader(
    "Choose PDF resumes",
    type=["pdf"],
    accept_multiple_files=True
)


# Job description
st.header("2. Enter Job Description")

job_description = st.text_area(
    "Paste the job description",
    height=200,
    placeholder="Enter required skills, qualifications and experience..."
)


# Analyse button
st.header("3. AI Candidate Analysis")

if st.button("Analyse with HireWise AI", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one resume.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        try:
            with st.spinner("HireWise AI is analysing all resumes..."):

                results = []

                for uploaded_file in uploaded_files:

                    resume_text = extract_resume_text(uploaded_file)
                    with st.expander(f"Check extracted text: {uploaded_file.name}"):
                        st.text(resume_text[:2000])

                    if not resume_text:
                        st.warning(
                            f"Could not extract readable text from "
                            f"{uploaded_file.name}."
                        )
                        continue

                    analysis = analyse_resume(
                        resume_text,
                        job_description
                    )

                    analysis["filename"] = uploaded_file.name
                    results.append(analysis)

                # Save results so they survive Streamlit reruns
                st.session_state.screening_results = results
                st.session_state.screening_job_description = job_description
                st.session_state.interview_questions = {}

                st.success("Resume analysis completed!")

        except json.JSONDecodeError:
            st.error(
                "The AI returned an unexpected response format. "
                "Please try again."
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")


# Display dashboard when results exist
if st.session_state.screening_results:

    results = st.session_state.screening_results

    # Rank candidates by match score
    ranked_results = sorted(
        results,
        key=lambda candidate: float(
            candidate.get("match_score", 0)
        ),
        reverse=True
    )

    st.divider()
    st.subheader("Candidate Ranking Dashboard")

    total_candidates = len(ranked_results)

    average_score = sum(
        float(candidate.get("match_score", 0))
        for candidate in ranked_results
    ) / total_candidates

    top_score = float(
        ranked_results[0].get("match_score", 0)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Candidates Analysed", total_candidates)
    col2.metric("Average Match Score", f"{average_score:.1f}%")
    col3.metric("Highest Match Score", f"{top_score:.1f}%")

    st.divider()

    # Candidate comparison
    st.subheader("Candidate Comparison")

    comparison_data = []

    for rank, candidate in enumerate(ranked_results, start=1):

        comparison_data.append({
            "Rank": rank,
            "Candidate": candidate.get("candidate_name", "Unknown"),
            "Match Score": candidate.get("match_score", 0),
            "Resume": candidate.get("filename", "Unknown")
        })

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    # CSV download
    comparison_df = pd.DataFrame(comparison_data)

    csv_data = comparison_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Candidate Report",
        data=csv_data,
        file_name="HireWise_Candidate_Report.csv",
        mime="text/csv"
    )

    st.divider()

    # Detailed candidate analysis
    st.subheader("Detailed Candidate Analysis")

    for index, candidate in enumerate(ranked_results):

        candidate_name = candidate.get(
            "candidate_name", "Unknown"
        )

        match_score = candidate.get("match_score", 0)

        with st.expander(
            f"{candidate_name} — {match_score}% match"
        ):

            st.write("**Resume:**", candidate["filename"])

            st.write(
                "**Email:**",
                candidate.get("email", "Not stated")
            )

            st.write(
                "**Phone:**",
                candidate.get("phone", "Not stated")
            )

            st.write(
                "**Skills:**",
                ", ".join(candidate.get("skills", []))
            )

            st.write(
                "**Education:**",
                ", ".join(candidate.get("education", []))
            )

            st.write(
                "**Experience:**",
                candidate.get("experience_summary", "Not stated")
            )

            st.write("**Matching Requirements:**")

            for item in candidate.get("matched_requirements", []):

                st.write(
                    f"- {item.get('requirement', '')}"
                )

                st.caption(
                    item.get("resume_evidence", "")
                )

            st.write("**Gaps or Unverified Requirements:**")

            gaps = candidate.get(
                "gaps_or_unverified_requirements", []
            )

            if gaps:
                for gap in gaps:
                    st.write(f"- {gap}")
            else:
                st.write("No unverified requirements identified.")

            st.write("**Recruiter Summary:**")

            st.info(
                candidate.get("recruiter_summary", "")
            )

            st.divider()

            # Interview question generator
            st.subheader("AI Interview Question Generator")

            question_key = f"questions_{index}"

            if st.button(
                "Generate Interview Questions",
                key=f"generate_{index}"
            ):

                try:
                    with st.spinner(
                        "Generating personalised interview questions..."
                    ):

                        questions = generate_interview_questions(
                            candidate,
                            st.session_state.screening_job_description
                        )

                        st.session_state.interview_questions[
                            question_key
                        ] = questions

                except Exception as error:
                    st.error(
                        f"Question generation failed: {error}"
                    )

            if question_key in st.session_state.interview_questions:

                st.markdown(
                    st.session_state.interview_questions[question_key]
                )

    st.warning(
        "AI-generated scores are estimates. Human review is required. "
        "HireWise AI does not make hiring decisions."
    )
