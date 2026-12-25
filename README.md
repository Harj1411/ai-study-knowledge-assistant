# AI Study & Knowledge Assistant (Major Project + Assignment 4)

An interactive, citation-grounded **AI Study & Knowledge Assistant** built with Python and **Gradio**, accompanied by a complete **20-question Evaluation Report** (10 Direct, 5 Multi-Passage, 5 Absent).

It works **completely offline out of the box** using a local TF-IDF RAG engine (`scikit-learn`), and automatically upgrades answer/summary/question synthesis to **Google Gemini (`gemini-2.5-flash`)** if you set `GEMINI_API_KEY` or `GOOGLE_API_KEY`.

## Project Structure

```text
WEEK4/
├── app.py                      # Gradio web interface (5 tabs)
├── assistant.py                # Core RAG engine, upload validator, summarizer & quiz generator
├── evaluate.py                 # 20-question evaluation runner (CSV + Markdown report)
├── generate_sample_docs.py     # Script that generated the 3 sample PDF course notes
├── test_questions.json         # 20-question benchmark (10 Direct, 5 Multi-Passage, 5 Absent)
├── evaluation_results.csv      # Detailed per-question evaluation log
├── evaluation_report.md        # Formatted Assignment 4 evaluation report
├── requirements.txt            # Python dependencies
├── README.md                   # Setup, usage, and demo script
└── sample_docs/
    ├── 01_python_programming_notes.pdf      (4 pages)
    ├── 02_machine_learning_fundamentals.pdf (4 pages)
    └── 03_database_systems_and_sql.pdf      (4 pages)
```

## Features Checklist

- **Load at least three text-based documents:** Preloads 3 multi-page PDF course notes (12 pages total) and supports uploading additional `.pdf`, `.txt`, and `.md` files.
- **Gradio chat interface:** Interactive Q&A with query telemetry (response time, source count, refusal status) and clickable example questions.
- **Document and page references:** Every grounded answer includes inline `[filename, Page X]` citations and a summary source list.
- **Summarize selected document:** Generates a section-by-section summary with page references.
- **Generate five practice questions:** Creates exactly 5 grounded study questions plus an answer key with page citations.
- **Handle missing information & invalid uploads:**
  - Declines out-of-scope/absent questions using cosine similarity and content-term coverage thresholds.
  - Rejects unsupported file types, empty (0-byte) files, corrupted files, invalid encodings, and scanned image-only PDFs with clear messages.
- **20-question evaluation report:** Embedded directly inside the Gradio app (`20-Question Evaluation Report` tab) and saved as both `evaluation_report.md` and `evaluation_results.csv`.

## Quick Start (Easy Run on Any System)

### Option 1: One-Click Launcher (Recommended)

- **Windows:** Double-click `run.bat` (or run `.\run.bat` in PowerShell).  
  It automatically creates a `.venv`, installs dependencies, starts the app, and opens your browser at `http://127.0.0.1:7860`.
- **macOS / Linux:**
  ```bash
  chmod +x run.sh
  ./run.sh
  ```
- **Share with any device (temporary public link):**
  - Windows: `.\run.bat --share`
  - macOS / Linux: `./run.sh --share`

### Option 2: Manual Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Harj1411/ai-study-knowledge-assistant.git
   cd ai-study-knowledge-assistant
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Enable Google Gemini synthesis:**
   See `.env.example`. Without an API key, the app runs seamlessly in **Local TF-IDF RAG (Offline)** mode.
   ```powershell
   $env:GEMINI_API_KEY="your-api-key-here"
   ```

4. **Run the evaluation (optional — reports are already generated):**
   ```bash
   python evaluate.py
   ```

5. **Launch the Gradio app:**
   ```bash
   python app.py
   ```
   Useful flags: `--share` (public link), `--port 7860`, `--host 0.0.0.0`, `--no-browser`.

## Latest Evaluation Summary (`evaluation_report.md`)

- **Total Questions:** 20 (10 Direct, 5 Multi-Passage, 5 Absent)
- **Answer Correctness:** **18/20 (90.0%)**
- **Source Accuracy:** **20/20 (100.0%)**
- **Appropriate Refusal / Non-Refusal Check:** **20/20 (100.0%)**
- **Average Response Time:** **5.12 ms** (offline TF-IDF mode)

## Suggested 2–3 Minute Demo Walkthrough

1. **0:00–0:30 — Overview & Documents Tab:** Show the 3 preloaded course PDFs in *Documents & Upload* and upload an invalid file (e.g., an image or empty `.txt`) to demonstrate graceful validation.
2. **0:30–1:15 — Chat Assistant Tab:**
   - Ask a **direct** question: *"Who created Python and when was it first released?"* (point out the `[01_python_programming_notes.pdf, Page 1]` citation and response time).
   - Ask a **multi-passage** question: *"How do normalization forms (1NF, 2NF, 3NF) and ACID constraints jointly protect database consistency and eliminate anomalies?"* (point out Page 3 + Page 4 citations).
   - Ask an **absent** question: *"What is the boiling point of liquid nitrogen in Kelvin?"* (show the assistant politely declining).
3. **1:15–1:55 — Summarize Document Tab:** Select `02_machine_learning_fundamentals.pdf` and click **Generate Summary**.
4. **1:55–2:25 — Practice Questions Tab:** Click **Generate 5 Practice Questions** and briefly scroll through the 5 questions + answer key with page references.
5. **2:25–2:55 — 20-Question Evaluation Report Tab:** Show the summary table, category breakdown, and per-question CSV log.
