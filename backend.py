import csv
import os
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
UPLOAD_DIR = DATA_DIR / "course_materials"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_FILE = DATA_DIR / "feedback.csv"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
TOP_K = int(os.getenv("TOP_K", "4"))

app = FastAPI(title="Study Coach AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

# Each item: {"text": ..., "source": ..., "page": ...}
COURSE_CHUNKS = []
VECTOR_INDEX = None
VECTOR_MATRIX = None

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    mode: str = "Simple"
    task: str = "Study a topic"
    history: List[dict] = []

class FeedbackRequest(BaseModel):
    message: str
    answer: str
    category: str
    comment: str = ""

def split_into_chunks(text: str, max_chars: int = 1100, overlap: int = 150):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + max_chars // 2:
                end = boundary
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def rebuild_index():
    global VECTOR_INDEX, VECTOR_MATRIX
    if not COURSE_CHUNKS:
        VECTOR_INDEX, VECTOR_MATRIX = None, None
        return
    VECTOR_INDEX = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    VECTOR_MATRIX = VECTOR_INDEX.fit_transform([x["text"] for x in COURSE_CHUNKS])

def load_saved_materials():
    for pdf_path in UPLOAD_DIR.glob("*.pdf"):
        try:
            reader = PdfReader(str(pdf_path))
            for page_num, page in enumerate(reader.pages, start=1):
                for chunk in split_into_chunks(page.extract_text() or ""):
                    COURSE_CHUNKS.append({
                        "text": chunk, "source": pdf_path.name, "page": page_num
                    })
        except Exception:
            continue
    rebuild_index()

def retrieve(query: str):
    if VECTOR_INDEX is None or VECTOR_MATRIX is None:
        return []
    query_vector = VECTOR_INDEX.transform([query])
    scores = cosine_similarity(query_vector, VECTOR_MATRIX).flatten()
    ranked = scores.argsort()[::-1]
    results = []
    for idx in ranked:
        if scores[idx] <= 0:
            continue
        item = COURSE_CHUNKS[int(idx)].copy()
        item["score"] = float(scores[idx])
        results.append(item)
        if len(results) >= TOP_K:
            break
    return results

def mode_instruction(mode: str):
    instructions = {
        "Hint": "Give a small hint only. Do not reveal the complete answer unless the student asks.",
        "Simple": "Explain in clear, simple language suitable for a university student. Include a short example.",
        "Step-by-Step": "Explain the solution or concept in numbered, logical steps. Explain why each step matters.",
        "Detailed": "Give a thorough explanation with definitions, reasoning, examples, and a short recap."
    }
    return instructions.get(mode, instructions["Simple"])

def call_ollama(prompt: str):
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=180
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Start Ollama and make sure the selected model is installed."
        )
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="The model took too long to respond. Please try again.")
    except requests.exceptions.HTTPError as exc:
        detail = "Ollama returned an error. Check the model name and Ollama status."
        try:
            detail = response.json().get("error", detail)
        except Exception:
            pass
        raise HTTPException(status_code=502, detail=detail) from exc

@app.on_event("startup")
def startup_event():
    load_saved_materials()

@app.get("/health")
def health():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        ollama_status = "connected"
    except Exception:
        ollama_status = "not_connected"
    return {
        "status": "ok",
        "ollama": ollama_status,
        "model": OLLAMA_MODEL,
        "indexed_chunks": len(COURSE_CHUNKS)
    }

@app.post("/upload")
async def upload_course_material(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename).name)
    destination = UPLOAD_DIR / safe_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    destination.write_bytes(content)
    try:
        reader = PdfReader(str(destination))
        new_chunks = []
        for page_num, page in enumerate(reader.pages, start=1):
            for chunk in split_into_chunks(page.extract_text() or ""):
                new_chunks.append({
                    "text": chunk, "source": safe_name, "page": page_num
                })
        if not new_chunks:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail="No selectable text was found. This PDF may be scanned; use a text-based PDF."
            )
        # Replace old chunks from the same file, then rebuild the index.
        global COURSE_CHUNKS
        COURSE_CHUNKS = [x for x in COURSE_CHUNKS if x["source"] != safe_name]
        COURSE_CHUNKS.extend(new_chunks)
        rebuild_index()
        return {"message": "PDF indexed successfully.", "filename": safe_name,
                "pages": len(reader.pages), "chunks_added": len(new_chunks)}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read this PDF: {exc}")

@app.post("/chat")
def chat(request: ChatRequest):
    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    retrieved = retrieve(question)
    if retrieved:
        context = "\n\n".join(
            f"[Source: {x['source']}, page {x['page']}]\n{x['text']}" for x in retrieved
        )
        source_rule = (
            "Answer using the course excerpts below. Cite a source only when the excerpt "
            "actually supports the statement, using [filename, p. X]. If the excerpts do not "
            "contain the answer, say that the uploaded course material does not provide enough "
            "information. You may add clearly separated general explanation, labelled as such."
        )
        source_status = "course_material"
    else:
        context = "No relevant course excerpts were retrieved."
        source_rule = (
            "No relevant course evidence is available. Be transparent: label your response "
            "as a general AI explanation, not a verified answer from the student's course. "
            "Do not invent chapter, page, or source references."
        )
        source_status = "general_ai"

    history_text = ""
    for item in request.history[-6:]:
        role = "Student" if item.get("role") == "user" else "Study Coach"
        content = str(item.get("content", ""))[:1200]
        history_text += f"{role}: {content}\n"

    task_guidance = {
        "Study a topic": "Help the student understand the topic.",
        "Practice questions": "Create one practice question related to the request. Let the student attempt it before revealing the answer. If they ask for the answer, explain it.",
        "Review a mistake": "Help diagnose the student's mistake kindly. Explain the likely misconception and how to correct it."
    }.get(request.task, "Help the student learn.")

    prompt = f"""
You are Study Coach AI, a supportive university study assistant.
Your purpose is to help students understand course material, practice, and learn from mistakes.
Never claim to be a human or a teacher. Never pretend you accessed materials that were not uploaded.

STUDENT'S CHOSEN HELP LEVEL ({request.mode}):
{mode_instruction(request.mode)}

TASK:
{task_guidance}

SOURCE TRANSPARENCY RULE:
{source_rule}

COURSE EXCERPTS:
{context}

RECENT CONVERSATION:
{history_text}

STUDENT'S MESSAGE:
{question}

Respond in a clear, respectful, student-friendly way. Follow the chosen help level.
If the request is unrelated to studying, briefly explain your scope and invite a study-related question.
"""
    answer = call_ollama(prompt)
    sources = []
    seen = set()
    for item in retrieved:
        key = (item["source"], item["page"])
        if key not in seen:
            sources.append({"file": item["source"], "page": item["page"]})
            seen.add(key)
    return {"answer": answer, "sources": sources, "source_status": source_status,
            "mode": request.mode, "task": request.task}

@app.post("/feedback")
def feedback(request: FeedbackRequest):
    categories = {"Helpful", "Incorrect", "Unclear", "Irrelevant", "Missing source"}
    if request.category not in categories:
        raise HTTPException(status_code=400, detail="Unknown feedback category.")
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not FEEDBACK_FILE.exists()
    with FEEDBACK_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "category", "message", "answer", "comment"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            request.category, request.message, request.answer, request.comment
        ])
    return {"recorded": True, "message": "Thank you. Your feedback has been recorded for review."}
