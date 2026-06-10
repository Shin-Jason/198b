import streamlit as st
import pdfplumber
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

PROMPT_TEMPLATE = """You are helping a section leader (SL) prepare to teach a CS section. Your job is to analyze the provided lecture slides and produce a focused, practical section prep guide that helps the SL facilitate — not just deliver — the material.

Structure your response with exactly these four sections:

## Key Concepts
List the most important concepts from these slides that students need to understand. For each concept, give a one or two sentence explanation in plain language.

## Likely Confusion Points
Identify the specific ideas, distinctions, or steps where students commonly get confused or ask questions. Be specific — name the concept and explain what the confusion usually looks like.

## Suggested Discussion Questions
Write 4–6 discussion questions an SL could use to check understanding or spark conversation in section. Make them open-ended and Socratic — questions that draw out student thinking rather than prompting the SL to just explain the answer.

## What NOT to Just Tell Students
Identify 2–3 concepts from these slides that students need to arrive at themselves to really understand. For each one, explain why telling them directly undermines learning, and suggest how to guide them toward the insight instead (e.g., through a question, a broken example, or a contrast).

Here are the lecture slides:

{slide_text}
"""

st.set_page_config(page_title="Section Prep Tool", layout="centered")
st.title("Section Prep Tool")
st.write("Upload a PDF of lecture slides to generate a section prep guide.")

uploaded_file = st.file_uploader("Upload lecture slides (PDF)", type="pdf")

if uploaded_file:
    with pdfplumber.open(uploaded_file) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
        slide_text = "\n\n---\n\n".join(pages)

    st.success(f"Loaded {len(pages)} slides.")

    if st.button("Generate Section Prep Guide"):
        if not slide_text.strip():
            st.error("Could not extract any text from this PDF. Make sure the slides are not image-only.")
        else:
            with st.spinner("Analyzing slides..."):
                stream = client.chat.completions.create(
                    model="openai/gpt-4o-mini",
                    messages=[
                        {
                            "role": "user",
                            "content": PROMPT_TEMPLATE.format(slide_text=slide_text),
                        }
                    ],
                    stream=True,
                )
                st.markdown("---")
                st.write_stream(stream)
