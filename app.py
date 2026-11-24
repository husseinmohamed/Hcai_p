import os
import requests
import streamlit as st

API_URL = os.getenv("STUDYCOACH_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="Study Coach AI", page_icon="📘", layout="wide")

st.markdown("""
<style>
.stApp { max-width: 1150px; margin: auto; }
.block-container { padding-top: 2rem; }
[data-testid="stChatMessage"] { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_question" not in st.session_state:
    st.session_state.last_question = ""
if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

st.title("📘 Study Coach AI")
st.caption("Your study companion. You choose how much help you receive.")

with st.sidebar:
    st.header("Your study settings")
    task = st.selectbox(
        "What would you like to do?",
        ["Study a topic", "Practice questions", "Review a mistake"]
    )
    mode = st.radio(
        "Choose your help level",
        ["Hint", "Simple", "Step-by-Step", "Detailed"],
        index=1,
        help="You can change this at any time, even during the same study session."
    )
    st.divider()
    st.subheader("Course materials")
    uploaded = st.file_uploader("Upload a course PDF", type=["pdf"])
    if st.button("Add course PDF", disabled=uploaded is None, use_container_width=True):
        try:
            with st.spinner("Reading and indexing your PDF..."):
                result = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=90
                )
                result.raise_for_status()
            data = result.json()
            st.success(f"Added {data['filename']} ({data['chunks_added']} text sections).")
        except requests.RequestException as exc:
            detail = "Could not upload the PDF."
            try:
                detail = exc.response.json().get("detail", detail)
            except Exception:
                pass
            st.error(detail)

    st.divider()
    text_size = st.select_slider("Text size", options=["Small", "Medium", "Large"], value="Medium")
    high_contrast = st.checkbox("High-contrast display", value=False)
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if text_size == "Large":
    st.markdown("<style>html, body, p, li {font-size: 1.15rem !important;}</style>", unsafe_allow_html=True)
elif text_size == "Small":
    st.markdown("<style>html, body, p, li {font-size: .92rem !important;}</style>", unsafe_allow_html=True)
if high_contrast:
    st.markdown("""
    <style>
    .stApp {background:#000 !important; color:#fff !important;}
    p, label, span, h1, h2, h3 {color:#fff !important;}
    [data-testid="stChatMessage"] {border:1px solid #fff;}
    </style>
    """, unsafe_allow_html=True)

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    if health.get("ollama") == "connected":
        st.success(f"AI service connected · Model: {health.get('model')} · Indexed sections: {health.get('indexed_chunks')}")
    else:
        st.warning("The API is running, but Ollama is not connected. Start Ollama before sending a question.")
except requests.RequestException:
    st.error("Cannot reach the backend. Start the FastAPI server using the instructions in README.md.")

st.markdown("### What can I help you study?")
st.write("Ask a question, request a hint, practise a concept, or share an answer you want to review.")
for item in st.session_state.messages:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("sources"):
            st.caption("Retrieved course references: " + " · ".join(
                f"{s['file']}, p. {s['page']}" for s in item["sources"]
            ))
        if item.get("source_status") == "general_ai":
            st.caption("General AI explanation — not verified against uploaded course material.")

prompt = st.chat_input("Ask Study Coach AI...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    history = st.session_state.messages[:-1]
    payload = {
        "message": prompt,
        "mode": mode,
        "task": task,
        "history": history
    }
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(f"{API_URL}/chat", json=payload, timeout=200)
                response.raise_for_status()
                data = response.json()
                answer = data["answer"]
                st.markdown(answer)
                if data.get("sources"):
                    st.caption("Retrieved course references: " + " · ".join(
                        f"{s['file']}, p. {s['page']}" for s in data["sources"]
                    ))
                else:
                    st.caption("General AI explanation — not verified against uploaded course material.")
                st.session_state.messages.append({
                    "role": "assistant", "content": answer,
                    "sources": data.get("sources", []),
                    "source_status": data.get("source_status")
                })
                st.session_state.last_question = prompt
                st.session_state.last_answer = answer
            except requests.RequestException as exc:
                detail = "The request failed. Check that the backend and Ollama are running."
                try:
                    detail = exc.response.json().get("detail", detail)
                except Exception:
                    pass
                st.error(detail)

if st.session_state.last_answer:
    st.divider()
    st.subheader("Was this response useful?")
    c1, c2, c3 = st.columns(3)
    selected_feedback = None
    if c1.button("👍 Helpful", use_container_width=True):
        selected_feedback = "Helpful"
    if c2.button("⚠️ Incorrect / unclear", use_container_width=True):
        selected_feedback = "Incorrect"
    if c3.button("📚 Missing source", use_container_width=True):
        selected_feedback = "Missing source"
    if selected_feedback:
        try:
            result = requests.post(f"{API_URL}/feedback", json={
                "message": st.session_state.last_question,
                "answer": st.session_state.last_answer,
                "category": selected_feedback,
                "comment": ""
            }, timeout=10)
            result.raise_for_status()
            st.success("Feedback recorded. It will be available for the team to review.")
        except requests.RequestException:
            st.error("Feedback could not be saved. Please try again.")

st.caption("Study Coach AI is an educational assistant. Check important answers against your instructor's material.")
