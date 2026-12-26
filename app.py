import streamlit as st
import ollama
from pypdf import PdfReader
from io import BytesIO

# Page Configuration
st.set_page_config(
    page_title="Grounded AI Study Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Grounded AI Study Assistant")
st.caption("Powered by Local AI | Gemma 3:1B")

MODEL = "gemma3:1b"

SYSTEM_PROMPT = """
You are Grounded AI Study Assistant.

You help students learn:
Python, Artificial Intelligence, Machine Learning,
Deep Learning, Data Science and Computer Science.

Rules:
1. Explain concepts in simple language.
2. If a PDF is uploaded, answer document questions
   using its content.
3. Mention relevant PDF page numbers when possible.
4. Never invent information from the PDF.
5. If information is missing, clearly say so.
6. Refuse harmful or illegal instructions.
"""

# Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""

# Sidebar
with st.sidebar:
    st.header("📁 Document Upload")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.pdf_name:
            try:
                reader = PdfReader(
                    BytesIO(uploaded_file.getvalue())
                )

                text = ""

                for page_no, page in enumerate(
                    reader.pages, start=1
                ):
                    page_text = page.extract_text() or ""

                    if page_text.strip():
                        text += (
                            f"\n[Page {page_no}]\n"
                            f"{page_text}\n"
                        )

                if text.strip():
                    st.session_state.pdf_text = text[:18000]
                    st.session_state.pdf_name = uploaded_file.name
                    st.success("PDF uploaded successfully!")
                else:
                    st.session_state.pdf_text = ""
                    st.session_state.pdf_name = ""
                    st.warning(
                        "No readable text found. "
                        "This may be a scanned PDF."
                    )

            except Exception as e:
                st.error(f"PDF Error: {e}")

    if st.session_state.pdf_name:
        st.info(f"Active PDF: {st.session_state.pdf_name}")

    if st.button("Remove PDF"):
        st.session_state.pdf_text = ""
        st.session_state.pdf_name = ""
        st.rerun()

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.caption("AI Model: Gemma 3:1B")
    st.caption("Mode: Local AI")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat Input
question = st.chat_input("Ask your study question...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Gemma AI is thinking..."):

            try:
                pdf_context = ""

                if st.session_state.pdf_text:
                    pdf_context = (
                        "\n\nUPLOADED PDF CONTENT:\n"
                        + st.session_state.pdf_text
                    )

                messages = [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT + pdf_context
                    }
                ]

                messages.extend(
                    st.session_state.messages
                )

                response = ollama.chat(
                    model=MODEL,
                    messages=messages
                )

                answer = response["message"]["content"]

                st.write(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

                st.caption("Powered by Gemma 3:1B Local AI")

            except Exception as e:
                st.error(f"Local AI Error: {e}")
                st.info(
                    "Check that Ollama is running and "
                    "gemma3:1b is installed."
                )

st.divider()
st.caption("Grounded AI Study Assistant | Local AI Project")
