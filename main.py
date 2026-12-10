import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import List, Literal, Optional

import chromadb
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Configuration & Clients
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "gapfinder.db"
CHROMA_PATH = DATA_DIR / "chroma_db"

env_file = BASE_DIR / ".env"
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

LLM_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "gemini-embedding-001"

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing or empty.")

genai_client = genai.Client(api_key=api_key)
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
chunks_collection = chroma_client.get_or_create_collection(
    name="study_chunks",
    metadata={"hnsw:space": "cosine"},
)

app = FastAPI(title="GapFinder AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Pydantic Schemas for Structured Generation
# ---------------------------------------------------------------------------
class SubtopicItem(BaseModel):
    id: str = Field(description="Short ID like T1.1, T1.2")
    title: str = Field(description="Clear subtopic name")


class TopicItem(BaseModel):
    id: str = Field(description="Short ID like T1, T2")
    title: str = Field(description="Main syllabus topic")
    subtopics: List[SubtopicItem] = Field(default_factory=list)


class SyllabusExtraction(BaseModel):
    topics: List[TopicItem]


class PastPaperMapping(BaseModel):
    question_excerpt: str
    matched_subtopic_id: str
    confidence_reason: str


class PastPaperMappingResult(BaseModel):
    mappings: List[PastPaperMapping]


class GeneratedQuestion(BaseModel):
    subtopic_id: str
    question: str
    options: List[str] = Field(min_length=4, max_length=4)
    correct_option_index: int = Field(ge=0, le=3)
    explanation: str
    citation_chunk_id: str = Field(description="Exact chunk_id from provided context")


class QuizGenerationResult(BaseModel):
    questions: List[GeneratedQuestion]


class AnswerEvaluationItem(BaseModel):
    question_id: str
    subtopic_id: str
    is_correct: bool
    feedback: str
    misconception_note: str


class QuizEvaluationResult(BaseModel):
    evaluations: List[AnswerEvaluationItem]


class GapReasonItem(BaseModel):
    subtopic_id: str
    diagnosis_reason: str


class GapReasonsResult(BaseModel):
    reasons: List[GapReasonItem]


class RevisionTask(BaseModel):
    day: int
    subtopic_id: str
    subtopic_title: str
    status_tier: str
    minutes: int
    action_steps: List[str]


class RevisionPlanResult(BaseModel):
    total_minutes_planned: int
    strategy_summary: str
    tasks: List[RevisionTask]


class GroundedAnswerResult(BaseModel):
    answer: str
    used_chunk_ids: List[str]
    grounded_in_material: bool


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    email: str
    password: str


class GenerateQuizRequest(BaseModel):
    user_id: str
    course_id: str
    num_questions: int = 6
    focus_subtopic_ids: Optional[List[str]] = None


class QuizSubmissionItem(BaseModel):
    question_id: str
    selected_option_index: int


class SubmitQuizRequest(BaseModel):
    user_id: str
    course_id: str
    quiz_id: str
    answers: List[QuizSubmissionItem]


class RevisionPlanRequest(BaseModel):
    user_id: str
    course_id: str
    days: int = 5
    hours_per_day: float = 2.0


class ExplainTopicRequest(BaseModel):
    user_id: str
    course_id: str
    topic_or_question: str
    subtopic_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Database Initialization & Demo Seeding
# ---------------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                name TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS courses (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                topics_json TEXT NOT NULL,
                exam_weights_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                chunk_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS quizzes (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                questions_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attempts (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                quiz_id TEXT NOT NULL,
                score_pct REAL NOT NULL,
                subtopic_scores_json TEXT NOT NULL,
                evaluations_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS gap_reports (
                user_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                report_json TEXT NOT NULL,
                PRIMARY KEY (user_id, course_id)
            );

            CREATE TABLE IF NOT EXISTS revision_plans (
                user_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                PRIMARY KEY (user_id, course_id)
            );
            """
        )
        seed_demo_data(conn)


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    result = genai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
    )
    return [emb.values for emb in result.embeddings]


def seed_demo_data(conn: sqlite3.Connection) -> None:
    demo_user_id = "user_demo_1"
    demo_course_id = "course_bio_demo"

    existing = conn.execute(
        "SELECT id FROM users WHERE email = ?", ("student@gapfinder.ai",)
    ).fetchone()
    if existing:
        return

    conn.execute(
        "INSERT INTO users (id, email, password, name) VALUES (?, ?, ?, ?)",
        (demo_user_id, "student@gapfinder.ai", "demo123", "Aarav Sharma (Demo)"),
    )

    topics = [
        {
            "id": "T1",
            "title": "Cell Energetics & Photosynthesis",
            "subtopics": [
                {"id": "T1.1", "title": "Light-Dependent Reactions"},
                {"id": "T1.2", "title": "Calvin Cycle & Carbon Fixation"},
            ],
        },
        {
            "id": "T2",
            "title": "Cellular Respiration",
            "subtopics": [
                {"id": "T2.1", "title": "Glycolysis & Citric Acid Cycle"},
                {"id": "T2.2", "title": "Oxidative Phosphorylation"},
            ],
        },
    ]
    exam_weights = {"T1.1": 4, "T1.2": 2, "T2.1": 3, "T2.2": 3}

    conn.execute(
        """
        INSERT INTO courses (id, user_id, title, topics_json, exam_weights_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            demo_course_id,
            demo_user_id,
            "Introductory Biology — Exam Prep",
            json.dumps(topics),
            json.dumps(exam_weights),
        ),
    )

    sample_chunks = [
        (
            "demo_c1",
            "Light-dependent reactions occur in the thylakoid membrane of chloroplasts. Chlorophyll absorbs light energy, driving photolysis of water to release oxygen, protons, and electrons. Electrons move through the electron transport chain to synthesize ATP and reduce NADP+ into NADPH.",
            {"user_id": demo_user_id, "course_id": demo_course_id, "filename": "Bio_Ch3_Notes.pdf", "doc_type": "notes", "page": 12},
        ),
        (
            "demo_c2",
            "The Calvin cycle takes place in the stroma and uses ATP and NADPH from the light reactions. The enzyme RuBisCO fixes carbon dioxide onto ribulose-1,5-bisphosphate (RuBP) to form 3-phosphoglycerate, eventually producing glyceraldehyde-3-phosphate (G3P).",
            {"user_id": demo_user_id, "course_id": demo_course_id, "filename": "Bio_Ch3_Notes.pdf", "doc_type": "notes", "page": 15},
        ),
        (
            "demo_c3",
            "Glycolysis occurs in the cytosol, breaking one glucose molecule into two pyruvate molecules with a net yield of 2 ATP and 2 NADH. Pyruvate then enters the mitochondrial matrix where the citric acid cycle generates NADH, FADH2, ATP, and CO2.",
            {"user_id": demo_user_id, "course_id": demo_course_id, "filename": "Bio_Ch4_Notes.pdf", "doc_type": "notes", "page": 21},
        ),
        (
            "demo_c4",
            "Oxidative phosphorylation occurs across the inner mitochondrial membrane. Electrons from NADH and FADH2 pass along complexes I-IV while pumping protons into the intermembrane space. Oxygen serves as the final electron acceptor to form water, and ATP synthase uses the proton gradient to make ATP.",
            {"user_id": demo_user_id, "course_id": demo_course_id, "filename": "Bio_Ch4_Notes.pdf", "doc_type": "notes", "page": 24},
        ),
    ]

    texts = [c[1] for c in sample_chunks]
    embeddings = embed_texts(texts)
    chunks_collection.upsert(
        ids=[c[0] for c in sample_chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[c[2] for c in sample_chunks],
    )

    conn.execute(
        "INSERT INTO documents (id, user_id, course_id, filename, doc_type, chunk_count) VALUES (?, ?, ?, ?, ?, ?)",
        ("doc_d1", demo_user_id, demo_course_id, "Bio_Ch3_Notes.pdf", "notes", 2),
    )
    conn.execute(
        "INSERT INTO documents (id, user_id, course_id, filename, doc_type, chunk_count) VALUES (?, ?, ?, ?, ?, ?)",
        ("doc_d2", demo_user_id, demo_course_id, "Bio_Ch4_Notes.pdf", "notes", 2),
    )

    gap_report = {
        "items": [
            {
                "subtopic_id": "T1.1",
                "subtopic_title": "Light-Dependent Reactions",
                "topic_title": "Cell Energetics & Photosynthesis",
                "mastery_pct": 25.0,
                "tier": "Weak",
                "exam_weight": 4,
                "priority_score": 300.0,
                "diagnosis_reason": "Missed 3 of 4 questions on thylakoid electron flow and NADP+ reduction (Bio_Ch3_Notes.pdf, p. 12).",
            },
            {
                "subtopic_id": "T2.2",
                "subtopic_title": "Oxidative Phosphorylation",
                "topic_title": "Cellular Respiration",
                "mastery_pct": 50.0,
                "tier": "Medium",
                "exam_weight": 3,
                "priority_score": 150.0,
                "diagnosis_reason": "Identified ATP synthase role but confused the final electron acceptor role of oxygen (Bio_Ch4_Notes.pdf, p. 24).",
            },
            {
                "subtopic_id": "T2.1",
                "subtopic_title": "Glycolysis & Citric Acid Cycle",
                "topic_title": "Cellular Respiration",
                "mastery_pct": 66.7,
                "tier": "Medium",
                "exam_weight": 3,
                "priority_score": 99.9,
                "diagnosis_reason": "Strong on cytosol location for glycolysis; needs one more check on net ATP vs. NADH yield (Bio_Ch4_Notes.pdf, p. 21).",
            },
            {
                "subtopic_id": "T1.2",
                "subtopic_title": "Calvin Cycle & Carbon Fixation",
                "topic_title": "Cell Energetics & Photosynthesis",
                "mastery_pct": 100.0,
                "tier": "Strong",
                "exam_weight": 2,
                "priority_score": 0.0,
                "diagnosis_reason": "Correctly identified stroma location and RuBisCO carbon fixation (Bio_Ch3_Notes.pdf, p. 15).",
            },
        ]
    }
    conn.execute(
        "INSERT INTO gap_reports (user_id, course_id, report_json) VALUES (?, ?, ?)",
        (demo_user_id, demo_course_id, json.dumps(gap_report)),
    )

    conn.execute(
        """
        INSERT INTO attempts (id, user_id, course_id, quiz_id, score_pct, subtopic_scores_json, evaluations_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "att_demo_1",
            demo_user_id,
            demo_course_id,
            "quiz_demo_0",
            58.3,
            json.dumps({"T1.1": 25.0, "T2.2": 50.0, "T2.1": 66.7, "T1.2": 100.0}),
            json.dumps([]),
        ),
    )


init_db()


# ---------------------------------------------------------------------------
# Layer 1 & 2: Ingestion & Pure Vector Retrieval (No LLM Hallucination)
# ---------------------------------------------------------------------------
def extract_text_pages(file_bytes: bytes, filename: str) -> List[tuple[int, str]]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        temp_file = DATA_DIR / f"tmp_{uuid.uuid4().hex}.pdf"
        temp_file.write_bytes(file_bytes)
        try:
            reader = PdfReader(str(temp_file))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append((idx, txt))
            return pages
        finally:
            if temp_file.exists():
                temp_file.unlink()
    else:
        text = file_bytes.decode("utf-8", errors="ignore").strip()
        return [(1, text)] if text else []


def chunk_pages(
    pages: List[tuple[int, str]], chunk_size: int = 650, overlap: int = 100
) -> List[tuple[int, str]]:
    chunks: List[tuple[int, str]] = []
    step = max(1, chunk_size - overlap)
    for page_num, text in pages:
        clean = " ".join(text.split())
        for start in range(0, len(clean), step):
            piece = clean[start : start + chunk_size].strip()
            if len(piece) >= 40:
                chunks.append((page_num, piece))
    return chunks


def retrieve_chunks(
    user_id: str, course_id: str, query_text: str, top_k: int = 4
) -> List[dict]:
    """Pure retrieval step: embeds query and fetches matching chunks + metadata from ChromaDB."""
    q_emb = embed_texts([query_text])
    if not q_emb:
        return []
    res = chunks_collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
        where={"$and": [{"user_id": user_id}, {"course_id": course_id}]},
    )
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]

    items = []
    for cid, doc, meta in zip(ids, docs, metas):
        items.append(
            {
                "chunk_id": cid,
                "text": doc,
                "filename": meta.get("filename", "Uploaded Material"),
                "doc_type": meta.get("doc_type", "notes"),
                "page": meta.get("page", 1),
            }
        )
    return items


# ---------------------------------------------------------------------------
# Layer 3: Grounded LLM Generation Helpers
# ---------------------------------------------------------------------------
def generate_structured(
    system_instruction: str, prompt: str, schema: type[BaseModel], temperature: float = 0.1
):
    response = genai_client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )
    return schema.model_validate_json(response.text)


def flatten_subtopics(topics: List[dict]) -> List[dict]:
    flat = []
    for t in topics:
        for st in t.get("subtopics", []):
            flat.append(
                {
                    "subtopic_id": st["id"],
                    "subtopic_title": st["title"],
                    "topic_id": t["id"],
                    "topic_title": t["title"],
                }
            )
    return flat


def classify_tier(score_pct: float) -> Literal["Weak", "Medium", "Strong"]:
    if score_pct < 50.0:
        return "Weak"
    if score_pct < 80.0:
        return "Medium"
    return "Strong"


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/auth/login")
def login(req: LoginRequest):
    with get_db() as conn:
        user = conn.execute(
            "SELECT id, email, name FROM users WHERE email = ? AND password = ?",
            (req.email.strip().lower(), req.password),
        ).fetchone()
        if not user:
            raise HTTPException(status_code=401, detail="Invalid credentials.")
        courses = conn.execute(
            "SELECT id, title FROM courses WHERE user_id = ?", (user["id"],)
        ).fetchall()
        return {
            "user": dict(user),
            "courses": [dict(c) for c in courses],
        }


@app.get("/api/workspace/{user_id}/{course_id}")
def get_workspace(user_id: str, course_id: str):
    with get_db() as conn:
        course = conn.execute(
            "SELECT * FROM courses WHERE id = ? AND user_id = ?", (course_id, user_id)
        ).fetchone()
        if not course:
            raise HTTPException(status_code=404, detail="Course not found.")

        docs = conn.execute(
            "SELECT id, filename, doc_type, chunk_count FROM documents WHERE user_id = ? AND course_id = ?",
            (user_id, course_id),
        ).fetchall()

        gap_row = conn.execute(
            "SELECT report_json FROM gap_reports WHERE user_id = ? AND course_id = ?",
            (user_id, course_id),
        ).fetchone()

        plan_row = conn.execute(
            "SELECT plan_json FROM revision_plans WHERE user_id = ? AND course_id = ?",
            (user_id, course_id),
        ).fetchone()

        attempts = conn.execute(
            "SELECT id, score_pct, subtopic_scores_json, created_at FROM attempts WHERE user_id = ? AND course_id = ? ORDER BY created_at ASC",
            (user_id, course_id),
        ).fetchall()

        return {
            "course": {
                "id": course["id"],
                "title": course["title"],
                "topics": json.loads(course["topics_json"]),
                "exam_weights": json.loads(course["exam_weights_json"]),
            },
            "documents": [dict(d) for d in docs],
            "gap_report": json.loads(gap_row["report_json"]) if gap_row else {"items": []},
            "revision_plan": json.loads(plan_row["plan_json"]) if plan_row else None,
            "attempts": [
                {
                    "id": a["id"],
                    "score_pct": a["score_pct"],
                    "subtopic_scores": json.loads(a["subtopic_scores_json"]),
                    "created_at": a["created_at"],
                }
                for a in attempts
            ],
        }


@app.post("/api/materials/upload")
async def upload_material(
    user_id: str = Form(...),
    course_id: Optional[str] = Form(None),
    course_title: str = Form("My Study Course"),
    doc_type: Literal["syllabus", "notes", "past_paper"] = Form("notes"),
    file: UploadFile = File(...),
):
    raw_bytes = await file.read()
    pages = extract_text_pages(raw_bytes, file.filename or "upload.txt")
    if not pages:
        raise HTTPException(status_code=400, detail="Could not extract text from file.")

    full_text = "\n".join(txt for _, txt in pages)

    with get_db() as conn:
        if not course_id:
            course_id = f"course_{uuid.uuid4().hex[:8]}"
            conn.execute(
                "INSERT INTO courses (id, user_id, title, topics_json, exam_weights_json) VALUES (?, ?, ?, ?, ?)",
                (course_id, user_id, course_title, json.dumps([]), json.dumps({})),
            )

        course = conn.execute(
            "SELECT * FROM courses WHERE id = ? AND user_id = ?", (course_id, user_id)
        ).fetchone()
        if not course:
            raise HTTPException(status_code=404, detail="Course not found.")

        topics = json.loads(course["topics_json"])
        exam_weights = json.loads(course["exam_weights_json"])

        if doc_type == "syllabus":
            extracted: SyllabusExtraction = generate_structured(
                system_instruction="You extract a structured syllabus topic and subtopic hierarchy strictly from the provided syllabus text.",
                prompt=f"Extract topics and subtopics from this syllabus:\n\n{full_text[:14000]}",
                schema=SyllabusExtraction,
            )
            topics = [t.model_dump() for t in extracted.topics]
            for st in flatten_subtopics(topics):
                exam_weights.setdefault(st["subtopic_id"], 1)

        chunks = chunk_pages(pages)
        doc_id = f"doc_{uuid.uuid4().hex[:8]}"
        ids, docs, metas = [], [], []
        for idx, (page_num, piece) in enumerate(chunks):
            cid = f"{doc_id}_c{idx}"
            ids.append(cid)
            docs.append(piece)
            metas.append(
                {
                    "user_id": user_id,
                    "course_id": course_id,
                    "filename": file.filename or "uploaded_file",
                    "doc_type": doc_type,
                    "page": page_num,
                }
            )

        if ids:
            embeddings = embed_texts(docs)
            chunks_collection.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)

        flat_sts = flatten_subtopics(topics)
        if doc_type == "past_paper" and flat_sts:
            mapped: PastPaperMappingResult = generate_structured(
                system_instruction="Map exam questions to the closest syllabus subtopic ID from the provided list.",
                prompt=(
                    f"Available subtopics: {json.dumps(flat_sts)}\n\n"
                    f"Past paper text:\n{full_text[:12000]}"
                ),
                schema=PastPaperMappingResult,
            )
            for m in mapped.mappings:
                if m.matched_subtopic_id in exam_weights:
                    exam_weights[m.matched_subtopic_id] += 1

        conn.execute(
            "UPDATE courses SET topics_json = ?, exam_weights_json = ? WHERE id = ?",
            (json.dumps(topics), json.dumps(exam_weights), course_id),
        )
        conn.execute(
            "INSERT INTO documents (id, user_id, course_id, filename, doc_type, chunk_count) VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, user_id, course_id, file.filename or "uploaded_file", doc_type, len(ids)),
        )

    return {
        "course_id": course_id,
        "doc_id": doc_id,
        "chunks_indexed": len(ids),
        "topics": topics,
        "exam_weights": exam_weights,
    }


@app.post("/api/quiz/generate")
def generate_quiz(req: GenerateQuizRequest):
    with get_db() as conn:
        course = conn.execute(
            "SELECT * FROM courses WHERE id = ? AND user_id = ?", (req.course_id, req.user_id)
        ).fetchone()
        if not course:
            raise HTTPException(status_code=404, detail="Course not found.")

    topics = json.loads(course["topics_json"])
    exam_weights = json.loads(course["exam_weights_json"])
    flat_sts = flatten_subtopics(topics)
    if not flat_sts:
        raise HTTPException(status_code=400, detail="Upload a syllabus first to define topics.")

    if req.focus_subtopic_ids:
        selected_sts = [s for s in flat_sts if s["subtopic_id"] in req.focus_subtopic_ids] or flat_sts
    else:
        selected_sts = sorted(
            flat_sts, key=lambda s: exam_weights.get(s["subtopic_id"], 1), reverse=True
        )

    context_bundle = []
    chunk_lookup = {}
    for st in selected_sts[:6]:
        retrieved = retrieve_chunks(
            req.user_id, req.course_id, f"{st['topic_title']} {st['subtopic_title']}", top_k=3
        )
        for rc in retrieved:
            chunk_lookup[rc["chunk_id"]] = rc
        context_bundle.append(
            {
                "subtopic_id": st["subtopic_id"],
                "subtopic_title": st["subtopic_title"],
                "retrieved_passages": retrieved,
            }
        )

    if not chunk_lookup:
        raise HTTPException(
            status_code=400, detail="No indexed study material chunks found for this course."
        )

    gen_result: QuizGenerationResult = generate_structured(
        system_instruction=(
            "You are a diagnostic exam writer. Generate multiple-choice questions strictly from the provided "
            "retrieved_passages. Every question must set citation_chunk_id to the exact chunk_id that supports it. "
            "Do not invent facts outside the retrieved passages."
        ),
        prompt=(
            f"Generate {req.num_questions} diagnostic multiple-choice questions using ONLY these passages:\n"
            f"{json.dumps(context_bundle)}"
        ),
        schema=QuizGenerationResult,
    )

    quiz_id = f"quiz_{uuid.uuid4().hex[:8]}"
    questions_payload = []
    for idx, q in enumerate(gen_result.questions):
        qid = f"q_{idx + 1}"
        cit = chunk_lookup.get(q.citation_chunk_id) or next(iter(chunk_lookup.values()))
        questions_payload.append(
            {
                "question_id": qid,
                "subtopic_id": q.subtopic_id,
                "question": q.question,
                "options": q.options,
                "correct_option_index": q.correct_option_index,
                "explanation": q.explanation,
                "citation": {
                    "chunk_id": cit["chunk_id"],
                    "filename": cit["filename"],
                    "page": cit["page"],
                    "snippet": cit["text"][:220],
                },
            }
        )

    with get_db() as conn:
        conn.execute(
            "INSERT INTO quizzes (id, user_id, course_id, questions_json) VALUES (?, ?, ?, ?)",
            (quiz_id, req.user_id, req.course_id, json.dumps(questions_payload)),
        )

    client_questions = [
        {
            "question_id": q["question_id"],
            "subtopic_id": q["subtopic_id"],
            "question": q["question"],
            "options": q["options"],
            "citation": q["citation"],
        }
        for q in questions_payload
    ]
    return {"quiz_id": quiz_id, "questions": client_questions}


@app.post("/api/quiz/submit")
def submit_quiz(req: SubmitQuizRequest):
    with get_db() as conn:
        quiz_row = conn.execute(
            "SELECT * FROM quizzes WHERE id = ? AND user_id = ? AND course_id = ?",
            (req.quiz_id, req.user_id, req.course_id),
        ).fetchone()
        course_row = conn.execute(
            "SELECT * FROM courses WHERE id = ? AND user_id = ?",
            (req.course_id, req.user_id),
        ).fetchone()
        if not quiz_row or not course_row:
            raise HTTPException(status_code=404, detail="Quiz or course not found.")

        existing_gap = conn.execute(
            "SELECT report_json FROM gap_reports WHERE user_id = ? AND course_id = ?",
            (req.user_id, req.course_id),
        ).fetchone()

    questions = json.loads(quiz_row["questions_json"])
    q_map = {q["question_id"]: q for q in questions}
    ans_map = {a.question_id: a.selected_option_index for a in req.answers}

    grading_input = []
    subtopic_counts: dict[str, list[int]] = {}

    for qid, q in q_map.items():
        selected = ans_map.get(qid, -1)
        is_correct = selected == q["correct_option_index"]
        st_id = q["subtopic_id"]
        subtopic_counts.setdefault(st_id, [0, 0])
        subtopic_counts[st_id][1] += 1
        if is_correct:
            subtopic_counts[st_id][0] += 1

        grading_input.append(
            {
                "question_id": qid,
                "subtopic_id": st_id,
                "question": q["question"],
                "student_choice": q["options"][selected] if 0 <= selected < 4 else "Unanswered",
                "correct_choice": q["options"][q["correct_option_index"]],
                "is_correct": is_correct,
                "grounding_explanation": q["explanation"],
            }
        )

    eval_res: QuizEvaluationResult = generate_structured(
        system_instruction="Provide clear, encouraging feedback explaining why each answer is right or wrong based on the provided grounding_explanation.",
        prompt=f"Evaluate these quiz responses:\n{json.dumps(grading_input)}",
        schema=QuizEvaluationResult,
    )

    total_q = max(1, len(questions))
    correct_q = sum(1 for item in grading_input if item["is_correct"])
    score_pct = round((correct_q / total_q) * 100.0, 1)

    subtopic_scores = {
        st_id: round((vals[0] / max(1, vals[1])) * 100.0, 1)
        for st_id, vals in subtopic_counts.items()
    }

    prior_items_map = {}
    if existing_gap:
        for it in json.loads(existing_gap["report_json"]).get("items", []):
            prior_items_map[it["subtopic_id"]] = it

    topics = json.loads(course_row["topics_json"])
    exam_weights = json.loads(course_row["exam_weights_json"])
    flat_sts = flatten_subtopics(topics)

    updated_items = []
    need_reason_for = []

    for st in flat_sts:
        sid = st["subtopic_id"]
        weight = exam_weights.get(sid, 1)
        if sid in subtopic_scores:
            mastery = subtopic_scores[sid]
            need_reason_for.append(
                {
                    "subtopic_id": sid,
                    "subtopic_title": st["subtopic_title"],
                    "mastery_pct": mastery,
                    "evaluations": [
                        e.model_dump() for e in eval_res.evaluations if e.subtopic_id == sid
                    ],
                }
            )
            reason = ""
        elif sid in prior_items_map:
            mastery = prior_items_map[sid]["mastery_pct"]
            reason = prior_items_map[sid]["diagnosis_reason"]
        else:
            mastery = 50.0
            reason = "Not yet tested in a diagnostic quiz; baseline set to Medium."

        tier = classify_tier(mastery)
        priority_score = round((100.0 - mastery) * weight, 1)
        updated_items.append(
            {
                "subtopic_id": sid,
                "subtopic_title": st["subtopic_title"],
                "topic_title": st["topic_title"],
                "mastery_pct": mastery,
                "tier": tier,
                "exam_weight": weight,
                "priority_score": priority_score,
                "diagnosis_reason": reason,
            }
        )

    if need_reason_for:
        reasons_res: GapReasonsResult = generate_structured(
            system_instruction="Write concise 1-sentence diagnostic reasons explaining why each subtopic received its mastery score.",
            prompt=f"Generate diagnosis reasons for:\n{json.dumps(need_reason_for)}",
            schema=GapReasonsResult,
        )
        reason_map = {r.subtopic_id: r.diagnosis_reason for r in reasons_res.reasons}
        for item in updated_items:
            if item["subtopic_id"] in reason_map:
                item["diagnosis_reason"] = reason_map[item["subtopic_id"]]

    updated_items.sort(key=lambda x: x["priority_score"], reverse=True)
    gap_report_payload = {"items": updated_items}

    with get_db() as conn:
        attempt_id = f"att_{uuid.uuid4().hex[:8]}"
        conn.execute(
            """
            INSERT INTO attempts (id, user_id, course_id, quiz_id, score_pct, subtopic_scores_json, evaluations_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt_id,
                req.user_id,
                req.course_id,
                req.quiz_id,
                score_pct,
                json.dumps(subtopic_scores),
                json.dumps([e.model_dump() for e in eval_res.evaluations]),
            ),
        )
        conn.execute(
            """
            INSERT INTO gap_reports (user_id, course_id, report_json)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id, course_id) DO UPDATE SET report_json = excluded.report_json
            """,
            (req.user_id, req.course_id, json.dumps(gap_report_payload)),
        )

    return {
        "attempt_id": attempt_id,
        "score_pct": score_pct,
        "evaluations": [e.model_dump() for e in eval_res.evaluations],
        "correct_answers": {q["question_id"]: q["correct_option_index"] for q in questions},
        "gap_report": gap_report_payload,
    }


@app.post("/api/plan/generate")
def generate_revision_plan(req: RevisionPlanRequest):
    with get_db() as conn:
        gap_row = conn.execute(
            "SELECT report_json FROM gap_reports WHERE user_id = ? AND course_id = ?",
            (req.user_id, req.course_id),
        ).fetchone()
    if not gap_row:
        raise HTTPException(status_code=400, detail="Complete a diagnostic quiz first.")

    items = json.loads(gap_row["report_json"]).get("items", [])
    total_minutes = int(max(30, req.days * req.hours_per_day * 60))

    plan_res: RevisionPlanResult = generate_structured(
        system_instruction=(
            "Build a time-boxed revision plan ordered by priority_score descending (Weakest + highest exam_weight first). "
            "Allocate roughly 65% of total_minutes to Weak topics, 25% to Medium topics, and 10% to Strong topics. "
            "Distribute tasks evenly across the requested number of days."
        ),
        prompt=(
            f"Days available: {req.days}, Hours/day: {req.hours_per_day}, Total minutes: {total_minutes}.\n"
            f"Prioritized gap items:\n{json.dumps(items)}"
        ),
        schema=RevisionPlanResult,
    )

    plan_payload = plan_res.model_dump()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO revision_plans (user_id, course_id, plan_json)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id, course_id) DO UPDATE SET plan_json = excluded.plan_json
            """,
            (req.user_id, req.course_id, json.dumps(plan_payload)),
        )
    return plan_payload


@app.post("/api/explain")
def explain_topic(req: ExplainTopicRequest):
    retrieved = retrieve_chunks(req.user_id, req.course_id, req.topic_or_question, top_k=4)
    if not retrieved:
        return {
            "answer": "No uploaded study material chunks were found for this course.",
            "citations": [],
            "grounded_in_material": False,
        }

    result: GroundedAnswerResult = generate_structured(
        system_instruction=(
            "You are 'Explain This Topic'. Answer ONLY using the provided context chunks. "
            "Do NOT use outside textbook or internet facts. If a detail is missing from the context chunks, "
            "explicitly state that it is not covered in the uploaded material."
        ),
        prompt=(
            f"Student question/topic: {req.topic_or_question}\n\n"
            f"Retrieved study material chunks:\n{json.dumps(retrieved)}"
        ),
        schema=GroundedAnswerResult,
    )

    used_set = set(result.used_chunk_ids)
    citations = [
        {
            "chunk_id": c["chunk_id"],
            "filename": c["filename"],
            "page": c["page"],
            "snippet": c["text"][:200],
        }
        for c in retrieved
        if not used_set or c["chunk_id"] in used_set
    ]

    return {
        "answer": result.answer,
        "citations": citations,
        "grounded_in_material": result.grounded_in_material,
    }