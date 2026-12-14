import spaces
import os
import re
from typing import Dict, List, Tuple
from google import genai
from google.genai import types

import gradio as gr
import pymupdf
from huggingface_hub import InferenceClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

APP_TITLE = "LearnMate AI | Academic Learning Assistant"
DEFAULT_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
MAX_CHARS_PER_CHUNK = 1400

# Note: this simple in-memory store is shared by the running Python process.
# It is suitable for a single-user class demo. It is not isolated per user.
SESSION: Dict[str, object] = {
    "chunks": [],
    "vectorizer": None,
    "matrix": None,
    "files": [],
}

@spaces.GPU(duration=5)
def zerogpu_compatibility_handler():
    return None

def extract_pdf(file_path: str) -> List[Dict]:
    """Extract text page by page so answers can cite their source pages."""
    if not file_path or not os.path.isfile(file_path):
        raise ValueError("One of the uploaded PDF files could not be found. Please upload it again.")

    pages: List[Dict] = []
    try:
        with pymupdf.open(file_path) as doc:
            for page_index, page in enumerate(doc):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append({
                        "source": os.path.basename(file_path),
                        "page": page_index + 1,
                        "text": page_text,
                    })
    except Exception as exc:
        raise ValueError(
            f"Could not read {os.path.basename(file_path)}. Please check that it is a valid, unencrypted PDF. Details: {exc}"
        ) from exc

    return pages


def split_pages(pages: List[Dict]) -> List[Dict]:
    chunks: List[Dict] = []
    for page in pages:
        clean_text = re.sub(r"\s+", " ", page["text"]).strip()
        for start in range(0, len(clean_text), MAX_CHARS_PER_CHUNK):
            piece = clean_text[start:start + MAX_CHARS_PER_CHUNK].strip()
            if piece:
                chunks.append({
                    "source": page["source"],
                    "page": page["page"],
                    "text": piece,
                })
    return chunks


def index_documents(files):
    if not files:
        return "Please upload at least one PDF."

    all_pages: List[Dict] = []
    names: List[str] = []

    try:
        for file_path in files:
            if not str(file_path).lower().endswith(".pdf"):
                continue
            names.append(os.path.basename(file_path))
            all_pages.extend(extract_pdf(file_path))

        chunks = split_pages(all_pages)
        if not chunks:
            return (
                "No readable text was found in the uploaded PDFs. "
                "If they contain scanned images, run OCR first and upload searchable PDFs."
            )

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=45000,
        )
        matrix = vectorizer.fit_transform([chunk["text"] for chunk in chunks])

        SESSION.update({
            "chunks": chunks,
            "vectorizer": vectorizer,
            "matrix": matrix,
            "files": names,
        })

        return (
            f"Successfully indexed {len(names)} PDF(s), {len(all_pages)} text page(s), "
            f"and {len(chunks)} searchable section(s).\n\nFiles: " + ", ".join(names)
        )
    except Exception as exc:
        return f"PDF processing failed: {exc}"


def retrieve(query: str, top_k: int = 5) -> List[Dict]:
    chunks = SESSION.get("chunks", [])
    vectorizer = SESSION.get("vectorizer")
    matrix = SESSION.get("matrix")

    if not chunks or vectorizer is None or matrix is None:
        return []

    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, matrix).ravel()
    best_indices = scores.argsort()[::-1][:top_k]

    results: List[Dict] = []
    for index in best_indices:
        if scores[index] > 0:
            item = dict(chunks[int(index)])
            item["score"] = float(scores[index])
            results.append(item)
    return results


def context_for(query: str, top_k: int = 5) -> Tuple[str, str]:
    hits = retrieve(query, top_k)
    if not hits:
        return "", "No matching passages found in the uploaded PDFs."

    context = "\n\n".join(
        f"[Source: {hit['source']}, page {hit['page']}]\n{hit['text']}"
        for hit in hits
    )
    references = "\n".join(
        f"- {hit['source']} — page {hit['page']}" for hit in hits
    )
    return context, references

def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 1200,
) -> str:

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise gr.Error(
            "GEMINI_API_KEY is missing. "
            "Add it under Space Settings → Variables and secrets."
        )

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )

        answer = response.text

        if not answer:
            raise gr.Error(
                "Gemini returned an empty response. Please try again."
            )

        return answer.strip()

    except gr.Error:
        raise

    except Exception as exc:
        raise gr.Error(
            "Gemini AI request failed. "
            f"Please check your API key, model availability, "
            f"and free-tier quota. Details: {exc}"
        ) from exc



def require_docs():
    if not SESSION.get("chunks"):
        raise gr.Error(
            "Upload your unit PDFs in the Documents tab and click 'Process PDFs' first."
        )


def summarize(topic, style, length):
    require_docs()
    query = (topic or "").strip() or (
        "main concepts, definitions, principles, processes and important points"
    )
    context, references = context_for(query, 8)
    if not context:
        raise gr.Error(
            "I couldn't find relevant text. Try a broader topic or check your uploaded PDFs."
        )

    prompt = f"""Create a study summary using ONLY the supplied document extracts.
Topic/request: {query}
Format: {style}
Length: {length}
Requirements:
- Use clear student-friendly language.
- Preserve important technical terms and definitions.
- Organise with headings and bullet points.
- Do not invent facts not supported by the extracts.
- If the requested topic is not covered, say so clearly.
- Add a short 'Quick revision' section.
Document extracts:
{context}"""

    answer = call_llm(
        "You are LearnMate AI, a careful academic study assistant. "
        "Ground every factual claim in the supplied extracts.",
        prompt,
        temperature=0.25,
        max_tokens=1600,
    )
    return answer + "\n\n**Source pages used**\n" + references


def make_quiz(topic, count, difficulty, question_type):
    require_docs()
    query = (topic or "").strip() or "important concepts across the uploaded units"
    context, references = context_for(query, 10)
    if not context:
        raise gr.Error("No relevant content found. Try another topic.")

    prompt = f"""Generate exactly {int(count)} {difficulty} {question_type} questions for university students.
Base them only on these study extracts. Prefer application, reasoning and short scenarios over memorisation.
For each question include:
1. Question
2. Four options labelled A-D (for MCQs; for short answer provide a model answer)
3. Correct answer
4. Brief explanation
5. Difficulty label
Return clean Markdown with numbered questions. Do not invent content.
Topic: {query}
Extracts:
{context}"""

    answer = call_llm(
        "You are an assessment designer. Questions and answers must be supported "
        "by the provided course material.",
        prompt,
        temperature=0.45,
        max_tokens=2200,
    )
    return answer + "\n\n**Source pages used**\n" + references


def predict_paper(subject, marks, duration, units):
    require_docs()
    subject_text = (subject or "").strip()
    query = (units or "").strip() or subject_text or (
        "key topics, learning outcomes, definitions, comparisons, diagrams and processes"
    )
    context, references = context_for(query, 12)
    if not context:
        raise gr.Error(
            "No relevant syllabus content found. Try entering unit names or broader keywords."
        )

    prompt = f"""Prepare a balanced MODEL / PRACTICE examination paper from the supplied notes.
Subject: {subject_text or 'Not specified'}
Total marks: {marks}
Duration: {duration}
Units or focus: {query}
Requirements:
- Create a plausible university-style paper with clear sections and marks per question.
- Cover the available units reasonably; include short, medium and long-answer questions.
- Avoid duplicate questions.
- Add internal choice only where appropriate.
- Ensure the sum of marks matches the requested total.
- Finish with a note that this is a practice paper based on uploaded materials, NOT a guarantee of the actual exam.
- Do not claim historical frequency or past-paper trends because no past papers were supplied.
Study extracts:
{context}"""

    answer = call_llm(
        "You are an academic exam-paper setter. Use only the supplied study extracts "
        "and follow the requested marks structure.",
        prompt,
        temperature=0.35,
        max_tokens=2400,
    )
    return answer + "\n\n**Basis / source pages**\n" + references


def flashcards(topic, count, level):
    require_docs()
    query = (topic or "").strip() or "key terms, concepts, processes and important facts"
    context, references = context_for(query, 10)
    if not context:
        raise gr.Error("No relevant content found for flashcards.")

    prompt = f"""Create {int(count)} useful revision flashcards at {level} level using only the extracts.
Format each as:
### Card N
**Front:** one focused question or prompt
**Back:** concise but complete answer
Cards should cover different concepts and avoid repetition. Keep answers easy to revise.
Topic: {query}
Extracts:
{context}"""

    answer = call_llm(
        "You create accurate study flashcards. Do not add unsupported facts.",
        prompt,
        temperature=0.35,
        max_tokens=1800,
    )
    return answer + "\n\n**Source pages used**\n" + references


def tutor(question, style):
    require_docs()
    question = (question or "").strip()
    if not question:
        raise gr.Error("Enter a question first.")

    context, references = context_for(question, 6)
    if not context:
        return (
            "I couldn't find an answer in the uploaded PDFs. "
            "Try rephrasing your question or upload the relevant unit."
        )

    prompt = f"""Answer the student's question using the supplied document extracts.
Student question: {question}
Explanation style: {style}
Rules:
- Start with a direct answer.
- Explain step by step in student-friendly language.
- Add an example only if it can be clearly labelled as an illustrative example.
- Do not pretend unsupported information is in the PDF.
- If the extracts are insufficient, state what is missing.
- End with 2 short points to remember.
Extracts:
{context}"""

    answer = call_llm(
        "You are a patient personal study tutor. Be accurate, clear and grounded "
        "in the uploaded course documents.",
        prompt,
        temperature=0.25,
        max_tokens=1400,
    )
    return answer + "\n\n**References**\n" + references


def clear_session():
    SESSION.update({
        "chunks": [],
        "vectorizer": None,
        "matrix": None,
        "files": [],
    })
    return "Session documents cleared."


custom_css = """
.gradio-container {
    max-width: 1180px !important;
}
#hero {
    padding: 24px;
    border-radius: 18px;
    background: linear-gradient(120deg, #172554, #4338ca);
    color: white;
}
#hero h1 {
    font-size: 2rem;
    margin-bottom: 6px;
}
#hero p {
    opacity: .92;
}
"""

with gr.Blocks(title=APP_TITLE) as demo:

    zerogpu_button = gr.Button(visible=False)

    zerogpu_button.click(
        fn=zerogpu_compatibility_handler,
        inputs=[],
        outputs=[]
    )

    gr.HTML(
        """
        <div id="hero">
          <h1>🎓 LearnMate AI</h1>
        </div>
        """
    )

    gr.Markdown(
        "**Getting started:** Upload searchable unit PDFs in Documents → click "
        "Process PDFs → open any learning module. Your uploaded text is indexed "
        "for this running session."
    )

    with gr.Tab("📚 Documents"):
        pdfs = gr.File(
            label="Upload one or more unit PDFs",
            file_types=[".pdf"],
            file_count="multiple",
            type="filepath",
        )
        with gr.Row():
            process_btn = gr.Button("Process PDFs", variant="primary")
            clear_btn = gr.Button("Clear session documents")
        doc_status = gr.Textbox(
            label="Processing status",
            lines=4,
            interactive=False,
        )
        process_btn.click(
            fn=index_documents,
            inputs=pdfs,
            outputs=doc_status,
        )
        clear_btn.click(
            fn=clear_session,
            inputs=None,
            outputs=doc_status,
        )
        gr.Markdown(
            "**Note:** Text-based PDFs are supported. Scanned/image-only PDFs need "
            "OCR before upload. Documents are held in temporary session memory and "
            "are not stored in a permanent user library by this app."
        )

    with gr.Tab("📝 Smart Summarizer"):
        s_topic = gr.Textbox(
            label="Topic or unit (optional)",
            placeholder="e.g. Transformer architecture",
        )
        with gr.Row():
            s_style = gr.Dropdown(
                [
                    "Structured notes",
                    "Exam-ready answer",
                    "Simple explanation",
                    "Key points and definitions",
                ],
                value="Structured notes",
                label="Summary format",
            )
            s_length = gr.Radio(
                ["Short", "Medium", "Detailed"],
                value="Medium",
                label="Length",
            )
        s_btn = gr.Button("Generate summary", variant="primary")
        s_out = gr.Markdown()
        s_btn.click(summarize, [s_topic, s_style, s_length], s_out)

    with gr.Tab("🧠 Scenario Quiz"):
        q_topic = gr.Textbox(label="Topic / unit (optional)")
        with gr.Row():
            q_count = gr.Slider(
                3, 15, value=5, step=1, label="Number of questions"
            )
            q_diff = gr.Dropdown(
                ["Easy", "Medium", "Hard", "Mixed"],
                value="Medium",
                label="Difficulty",
            )
            q_type = gr.Dropdown(
                [
                    "scenario-based MCQ",
                    "application-based MCQ",
                    "short-answer",
                ],
                value="scenario-based MCQ",
                label="Question type",
            )
        q_btn = gr.Button("Generate quiz", variant="primary")
        q_out = gr.Markdown()
        q_btn.click(make_quiz, [q_topic, q_count, q_diff, q_type], q_out)

    with gr.Tab("📄 Exam Paper Predictor"):
        e_subject = gr.Textbox(
            label="Subject name",
            placeholder="e.g. Generative AI",
        )
        with gr.Row():
            e_marks = gr.Dropdown(
                ["50", "60", "70", "80", "100"],
                value="60",
                label="Total marks",
            )
            e_duration = gr.Dropdown(
                ["2 hours", "2.5 hours", "3 hours"],
                value="3 hours",
                label="Exam duration",
            )
        e_units = gr.Textbox(
            label="Units / focus areas (optional)",
            placeholder="e.g. Unit 1, Unit 2, RAG, transformers",
        )
        e_btn = gr.Button("Generate practice paper", variant="primary")
        e_out = gr.Markdown()
        e_btn.click(
            predict_paper,
            [e_subject, e_marks, e_duration, e_units],
            e_out,
        )
        gr.Markdown(
            "> This module generates a practice paper from the uploaded material. "
            "It does not claim to know the actual upcoming paper. Historical trend "
            "analysis can be added when previous papers are uploaded."
        )

    with gr.Tab("🗂️ Flashcards"):
        f_topic = gr.Textbox(label="Topic / unit (optional)")
        with gr.Row():
            f_count = gr.Slider(
                5, 30, value=10, step=1, label="Number of cards"
            )
            f_level = gr.Dropdown(
                ["Beginner", "Intermediate", "Exam revision"],
                value="Exam revision",
                label="Study level",
            )
        f_btn = gr.Button("Create flashcards", variant="primary")
        f_out = gr.Markdown()
        f_btn.click(flashcards, [f_topic, f_count, f_level], f_out)

    with gr.Tab("💬 Personal Study Tutor"):
        t_question = gr.Textbox(
            label="Ask a question from your uploaded notes",
            lines=3,
            placeholder="Explain the difference between RAG and fine-tuning.",
        )
        t_style = gr.Dropdown(
            [
                "Simple language",
                "Step-by-step explanation",
                "Exam answer format",
            ],
            value="Simple language",
            label="Explanation style",
        )
        t_btn = gr.Button("Ask LearnMate", variant="primary")
        t_out = gr.Markdown()
        t_btn.click(tutor, [t_question, t_style], t_out)

    gr.Markdown(
        "---\n<small>LearnMate AI · Academic learning support · Verify generated "
        "answers against your course material and lecturer guidance.</small>"
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="blue"
        ),
        css=custom_css,
        show_error=True,
        ssr_mode=False
    )