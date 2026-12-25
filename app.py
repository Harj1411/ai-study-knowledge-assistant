"""Enhanced Gradio web interface for the AI Study & Knowledge Assistant."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from assistant import StudyAssistant

BASE_DIR = Path(__file__).parent
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
EVAL_REPORT_PATH = BASE_DIR / "evaluation_report.md"
EVAL_CSV_PATH = BASE_DIR / "evaluation_results.csv"

assistant = StudyAssistant(use_gemini_if_available=True)
if SAMPLE_DOCS_DIR.exists():
    assistant.load_directory(SAMPLE_DOCS_DIR)


CUSTOM_CSS = """
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

.hero-banner {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 48%, #4f46e5 100%);
    color: #ffffff;
    padding: 28px 32px;
    border-radius: 18px;
    margin-bottom: 18px;
    box-shadow: 0 12px 30px rgba(49, 46, 129, 0.22);
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.hero-banner h1 {
    margin: 0 0 8px 0 !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
    color: #ffffff !important;
}
.hero-banner p {
    margin: 0 0 16px 0 !important;
    color: #e0e7ff !important;
    font-size: 1rem !important;
    line-height: 1.5;
    max-width: 780px;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #ffffff;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 8px 0 18px 0;
}
@media (max-width: 820px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.kpi-card {
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    font-weight: 700;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #1e293b;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #4f46e5;
    font-weight: 600;
    margin-top: 4px;
}

.side-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 12px;
}
.side-card h3 {
    margin: 0 0 8px 0 !important;
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    color: #1e293b !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.source-pill {
    display: inline-block;
    background: #eef2ff;
    color: #3730a3;
    border: 1px solid #c7d2fe;
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 600;
    margin: 4px 4px 0 0;
}
.refusal-pill {
    display: inline-block;
    background: #fef2f2;
    color: #991b1b;
    border: 1px solid #fecaca;
    padding: 6px 10px;
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 600;
}
.section-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px 22px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}

.tabs > .tab-nav button {
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 10px 18px !important;
    border-radius: 10px 10px 0 0 !important;
}
.tabs > .tab-nav button.selected {
    color: #4338ca !important;
    border-bottom: 3px solid #4f46e5 !important;
}
.footer-note {
    text-align: center;
    color: #64748b;
    font-size: 0.82rem;
    margin-top: 18px;
    padding-top: 12px;
    border-top: 1px solid #e2e8f0;
}
"""


def _doc_choices(include_all: bool = False) -> list[str]:
    docs = assistant.list_documents()
    if include_all:
        return ["All Documents"] + docs
    return docs


def _hero_html() -> str:
    doc_count = len(assistant.documents)
    page_count = len(assistant.chunks)
    return f"""
    <div class="hero-banner">
      <h1>AI Study &amp; Knowledge Assistant</h1>
      <p>
        Ask questions across your course notes with verified <strong>document &amp; page citations</strong>,
        generate structured summaries, practice with 5 quiz questions, and inspect the 20-question evaluation benchmark.
      </p>
      <div class="hero-badges">
        <span class="hero-badge">📚 {doc_count} Documents</span>
        <span class="hero-badge">📄 {page_count} Indexed Pages</span>
        <span class="hero-badge">⚡ {assistant.mode}</span>
        <span class="hero-badge">🎯 Eval: 18/20 Correct · 100% Source Accuracy</span>
      </div>
    </div>
    """


def _docs_dataframe() -> pd.DataFrame:
    rows = []
    for name in assistant.list_documents():
        rec = assistant.documents[name]
        rows.append(
            {
                "Document": rec.name,
                "Pages": rec.num_pages,
                "Characters": f"{rec.num_chars:,}",
                "Status": "Ready",
            }
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Document", "Pages", "Characters", "Status"])


def _sidebar_docs_html() -> str:
    if not assistant.documents:
        return '<div class="side-card"><h3>Active Knowledge Base</h3><p>No documents loaded.</p></div>'
    items = "".join(
        f'<div style="font-size:0.84rem;color:#334155;padding:4px 0;border-bottom:1px solid #e2e8f0;">'
        f'<strong>{name}</strong><br><span style="color:#64748b;">{assistant.documents[name].num_pages} pages</span></div>'
        for name in assistant.list_documents()
    )
    return f'<div class="side-card"><h3>Active Knowledge Base</h3>{items}</div>'


def _sources_html(sources: list[str], refused: bool = False) -> str:
    if refused:
        return (
            '<div class="side-card"><h3>Retrieved Sources</h3>'
            '<span class="refusal-pill">Declined — topic not found in uploaded documents</span></div>'
        )
    if not sources:
        return (
            '<div class="side-card"><h3>Retrieved Sources</h3>'
            '<p style="font-size:0.84rem;color:#64748b;margin:0;">Ask a question to view cited document &amp; page references here.</p></div>'
        )
    pills = "".join(f'<span class="source-pill">📄 {src}</span>' for src in sources)
    return f'<div class="side-card"><h3>Retrieved Sources</h3><div>{pills}</div></div>'


def _load_eval_report() -> tuple[str, pd.DataFrame | None, str]:
    report_md = (
        EVAL_REPORT_PATH.read_text(encoding="utf-8")
        if EVAL_REPORT_PATH.exists()
        else "Evaluation report not generated yet. Run `python evaluate.py` to create it."
    )
    df = pd.read_csv(EVAL_CSV_PATH) if EVAL_CSV_PATH.exists() else None
    if df is not None and len(df) > 0:
        total = len(df)
        correct = int((df["Answer Correct"] == "Pass").sum())
        sources = int((df["Source Accurate"] == "Pass").sum())
        refusals = int((df["Refusal Check"] == "Pass").sum())
        avg_ms = float(df["Response Time (ms)"].mean())
        kpi_html = f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Answer Correctness</div>
            <div class="kpi-value">{correct}/{total}</div>
            <div class="kpi-sub">{100*correct/total:.1f}% accuracy</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Source Accuracy</div>
            <div class="kpi-value">{sources}/{total}</div>
            <div class="kpi-sub">{100*sources/total:.1f}% exact citations</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Refusal Check</div>
            <div class="kpi-value">{refusals}/{total}</div>
            <div class="kpi-sub">{100*refusals/total:.1f}% appropriate</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Avg Response Time</div>
            <div class="kpi-value">{avg_ms:.2f} ms</div>
            <div class="kpi-sub">Local TF-IDF retrieval</div>
          </div>
        </div>
        """
    else:
        kpi_html = ""
    return report_md, df, kpi_html


def _initial_chat() -> list[dict[str, str]]:
    return [
        {
            "role": "assistant",
            "content": (
                "Welcome to the **AI Study & Knowledge Assistant**! 👋\n\n"
                "I currently have **3 course documents (12 pages)** loaded. Ask me anything about "
                "**Python Programming**, **Machine Learning Fundamentals**, or **Database Systems & SQL** — "
                "I will answer with exact document & page citations, and politely decline topics that aren't in your notes."
            ),
        }
    ]


def handle_chat(message: str, history: list[dict[str, str]] | None):
    history = list(history or [])
    question = (message or "").strip()
    if not question:
        return "", history, "Ready", "0", "Waiting for question", _sources_html([])

    result = assistant.answer_question(question)
    status_label = "Declined (Unsupported)" if result["refused"] else "Answered · Grounded"
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"]})

    return (
        "",
        history,
        f"{result['response_time_ms']:.2f} ms",
        str(len(result["sources"])),
        status_label,
        _sources_html(result["sources"], refused=result["refused"]),
    )


def handle_clear_chat():
    return _initial_chat(), "—", "0", "Cleared", _sources_html([])


def handle_upload(files):
    if not files:
        return (
            "No files selected. Please upload `.pdf`, `.txt`, or `.md` files.",
            _docs_dataframe(),
            _sidebar_docs_html(),
            _hero_html(),
            gr.update(choices=_doc_choices(False)),
            gr.update(choices=_doc_choices(True)),
        )

    messages = []
    for f in files:
        fpath = f if isinstance(f, str) else getattr(f, "name", str(f))
        ok, msg = assistant.load_file(fpath)
        prefix = "✅ [LOADED]" if ok else "⛔ [REJECTED]"
        messages.append(f"{prefix} {msg}")

    docs = _doc_choices(False)
    default_doc = docs[0] if docs else None
    return (
        "\n".join(messages),
        _docs_dataframe(),
        _sidebar_docs_html(),
        _hero_html(),
        gr.update(choices=docs, value=default_doc),
        gr.update(choices=_doc_choices(True), value="All Documents"),
    )


def handle_reset_samples():
    assistant.clear_documents()
    results = assistant.load_directory(SAMPLE_DOCS_DIR)
    msgs = [f"{'✅ [LOADED]' if ok else '⛔ [REJECTED]'} {msg}" for _, ok, msg in results]
    docs = _doc_choices(False)
    default_doc = docs[0] if docs else None
    return (
        "\n".join(msgs) if msgs else "No sample documents found.",
        _docs_dataframe(),
        _sidebar_docs_html(),
        _hero_html(),
        gr.update(choices=docs, value=default_doc),
        gr.update(choices=_doc_choices(True), value="All Documents"),
    )


def handle_summarize(doc_name: str):
    return assistant.summarize_document(doc_name)


def handle_practice_questions(doc_name: str):
    return assistant.generate_practice_questions(doc_name)


def build_app() -> gr.Blocks:
    docs = _doc_choices(False)
    default_doc = docs[0] if docs else None
    eval_md, eval_df, eval_kpi_html = _load_eval_report()

    with gr.Blocks(title="AI Study & Knowledge Assistant") as demo:
        hero_html = gr.HTML(value=_hero_html())

        with gr.Tabs(elem_classes=["tabs"]):
            # Tab 1: Chat Assistant
            with gr.Tab("💬 Chat Assistant"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            value=_initial_chat(),
                            height=440,
                            label="Conversation",
                            show_label=False,
                        )
                        with gr.Row():
                            msg_box = gr.Textbox(
                                placeholder="Ask a question about your course notes (e.g., What are the four ACID properties?)...",
                                show_label=False,
                                scale=5,
                                container=False,
                            )
                            send_btn = gr.Button("Ask →", variant="primary", scale=1)
                        with gr.Row():
                            latency_box = gr.Textbox(label="Response Time", value="—", interactive=False, scale=1)
                            source_count_box = gr.Textbox(label="Sources Cited", value="0", interactive=False, scale=1)
                            status_box = gr.Textbox(label="Grounding Status", value="Ready", interactive=False, scale=2)
                            clear_btn = gr.Button("Clear", scale=1)

                    with gr.Column(scale=1):
                        sidebar_docs = gr.HTML(value=_sidebar_docs_html())
                        sources_panel = gr.HTML(value=_sources_html([]))
                        gr.HTML('<div class="side-card"><h3>Try Sample Questions</h3><p style="font-size:0.8rem;color:#64748b;margin:0;">Click any prompt below to auto-fill.</p></div>')

                gr.Examples(
                    examples=[
                        "Who created Python and when was it first released?",
                        "What is the difference between precision and recall?",
                        "What are the four ACID properties of reliable database transactions?",
                        "How do normalization forms (1NF, 2NF, 3NF) and ACID constraints jointly protect database consistency and eliminate anomalies?",
                        "What is the boiling point of liquid nitrogen in Kelvin?",
                    ],
                    inputs=msg_box,
                    label="Example Prompts (Direct, Multi-Passage & Refusal Test)",
                )

                send_btn.click(
                    handle_chat,
                    inputs=[msg_box, chatbot],
                    outputs=[msg_box, chatbot, latency_box, source_count_box, status_box, sources_panel],
                )
                msg_box.submit(
                    handle_chat,
                    inputs=[msg_box, chatbot],
                    outputs=[msg_box, chatbot, latency_box, source_count_box, status_box, sources_panel],
                )
                clear_btn.click(
                    handle_clear_chat,
                    outputs=[chatbot, latency_box, source_count_box, status_box, sources_panel],
                )

            # Tab 2: Documents & Upload
            with gr.Tab("📂 Documents & Upload"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown(
                            "### Upload Course Notes\n"
                            "Supported formats: **`.pdf`**, **`.txt`**, **`.md`**. "
                            "Unsupported file types, empty files, corrupted PDFs, and scanned image-only PDFs are rejected safely."
                        )
                        upload_input = gr.File(
                            label="Drop or select course documents",
                            file_count="multiple",
                        )
                        with gr.Row():
                            upload_btn = gr.Button("Validate & Load Files", variant="primary")
                            reset_btn = gr.Button("Reset to 3 Sample PDFs")
                        upload_status = gr.Textbox(label="Validation Log", lines=5, interactive=False)
                    with gr.Column(scale=2):
                        gr.Markdown("### Indexed Document Library")
                        docs_table = gr.Dataframe(
                            value=_docs_dataframe(),
                            label="Loaded Documents",
                            interactive=False,
                        )

            # Tab 3: Summarize Document
            with gr.Tab("📝 Summarize"):
                with gr.Row():
                    summary_dropdown = gr.Dropdown(
                        choices=docs,
                        value=default_doc,
                        label="Choose a Document to Summarize",
                        scale=4,
                    )
                    summary_btn = gr.Button("Generate Summary", variant="primary", scale=1)
                with gr.Group(elem_classes=["section-card"]):
                    summary_out = gr.Markdown(
                        value="*Select a document above and click **Generate Summary** to view section-by-section highlights with page references.*"
                    )
                summary_btn.click(handle_summarize, inputs=summary_dropdown, outputs=summary_out)

            # Tab 4: Practice Questions
            with gr.Tab("🎯 Practice Quiz (5)"):
                with gr.Row():
                    quiz_dropdown = gr.Dropdown(
                        choices=_doc_choices(True),
                        value="All Documents",
                        label="Choose Study Material Scope",
                        scale=4,
                    )
                    quiz_btn = gr.Button("Generate 5 Practice Questions", variant="primary", scale=1)
                with gr.Group(elem_classes=["section-card"]):
                    quiz_out = gr.Markdown(
                        value="*Select a scope above and click **Generate 5 Practice Questions** to create a 5-question quiz with an answer key and page citations.*"
                    )
                quiz_btn.click(handle_practice_questions, inputs=quiz_dropdown, outputs=quiz_out)

            # Tab 5: Evaluation Report
            with gr.Tab("📊 Evaluation Report"):
                gr.HTML(value=eval_kpi_html)
                with gr.Group(elem_classes=["section-card"]):
                    gr.Markdown(value=eval_md)
                gr.Dataframe(
                    value=eval_df,
                    label="Full 20-Question Benchmark Log",
                    interactive=False,
                )

        gr.HTML(
            '<div class="footer-note">'
            'AI Study &amp; Knowledge Assistant · Citation-Grounded RAG · Assignment 4 &amp; Major Project'
            '</div>'
        )

        upload_btn.click(
            handle_upload,
            inputs=upload_input,
            outputs=[upload_status, docs_table, sidebar_docs, hero_html, summary_dropdown, quiz_dropdown],
        )
        reset_btn.click(
            handle_reset_samples,
            outputs=[upload_status, docs_table, sidebar_docs, hero_html, summary_dropdown, quiz_dropdown],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Study & Knowledge Assistant")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio share link")
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()

    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate", neutral_hue="slate")
    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        theme=theme,
        css=CUSTOM_CSS,
    )
