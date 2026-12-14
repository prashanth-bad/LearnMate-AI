---
title: LearnMate AI - Academic Learning Assistant
emoji: 🎓
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
sdk_version: 6.33.0
---

# LearnMate AI — Academic Learning Assistant

A document-grounded Generative AI learning application built with Python, Gradio, Hugging Face Inference, PyMuPDF and TF-IDF retrieval.

## Five modules

1. **Smart PDF Summarizer** — creates structured, student-friendly summaries from uploaded course PDFs.
2. **Scenario-Based Quiz Generator** — creates application-oriented questions, answers and explanations.
3. **Exam Paper Predictor** — generates a practice/model paper from the uploaded syllabus and notes. It does not claim to predict the actual exam or historical trends without previous papers.
4. **AI Flashcard Generator** — creates question-and-answer revision cards.
5. **Personal Study Tutor** — answers questions using relevant passages retrieved from the uploaded PDFs and provides source filename/page references.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set your own Hugging Face access token as an environment variable:

```powershell
$env:HF_TOKEN="hf_your_own_token_here"
$env:HF_MODEL="Qwen/Qwen2.5-7B-Instruct"
python app.py
```

Never commit a real token. `.env` and local secret files are excluded by `.gitignore`.

## Deploy to your existing Hugging Face Space

1. Copy these project files into your cloned Space repository.
2. In the Space, open **Settings → Variables and secrets**.
3. Add a **Secret** named `HF_TOKEN` and paste your own Hugging Face access token.
4. Optionally add a **Variable** named `HF_MODEL` with a model supported by your Inference Provider/account. The default in `app.py` is `Qwen/Qwen2.5-7B-Instruct`.
5. Commit and push the files. The Space will install `requirements.txt` and launch `app.py`.

Create a token at https://huggingface.co/settings/tokens. Use a token with the permissions required for inference. Never paste your token into chat, source code, screenshots, or a public repository.

## How it works

- **PDF extraction:** PyMuPDF reads each page and preserves its filename and page number.
- **Chunking:** Extracted text is divided into smaller passages.
- **Retrieval:** TF-IDF ranks passages relevant to each module's topic or question.
- **Generation:** Hugging Face Inference generates the requested learning material from retrieved passages.
- **Grounding:** Outputs include source-page references. The tutor is instructed to say when the uploaded text does not support an answer.

## Important limitations

- Text-based PDFs are supported directly. Scanned PDFs need OCR before upload.
- The document index is held in temporary in-memory session state; it is not a permanent database.
- Inference availability, model access, rate limits and costs depend on the model/provider and your Hugging Face account.
- Generated answers can still contain mistakes. Verify them against the original notes and lecturer's instructions.
- Exam paper generation is a study aid, not a guarantee of actual exam questions. Historical trend analysis requires previous question papers.

## Suggested evaluation tests

1. Upload two PDFs from different units and confirm both appear in the processing status.
2. Ask the tutor a question whose answer is clearly present and verify the cited filename/page.
3. Ask a question not covered in the PDFs and confirm the app says the material is insufficient.
4. Generate a quiz and manually check whether answers match the notes.
5. Generate a model paper and check that the mark total matches the selected total.
6. Upload a scanned PDF and confirm the app explains the OCR limitation.

## Academic integrity

This application is an independent implementation. Document your own design decisions, test cases, screenshots, and contribution in your project report. Acknowledge libraries and AI services used.