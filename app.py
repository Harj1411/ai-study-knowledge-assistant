"""Gradio web interface for the AI Study & Knowledge Assistant."""

from __future__ import annotations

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


def _doc_choices(include_all: bool = False) -> list[str]:
    docs = assistant.list_documents()
    if include_all:
        return ["All Documents"] + docs
    return docs


def _load_eval_report() -> tuple[str, pd.DataFrame | None]:
    report_md = (
        EVAL_REPORT_PATH.read_text(encoding="utf-8")
        if EVAL_REPORT_PATH.exists()
        else "Evaluation report not generated yet. Run `python evaluate.py` to create it."
    )
    df = pd.read_csv(EVAL_CSV_PATH) if EVAL_CSV_PATH.exists() else None
    return report_md, df


def handle_chat(message: str, history: list[dict[str, str]] | None):
    history = list(history or [])
    question = (message or "").strip()
    if not question:
        return "", history, "Please type a question first."

    result = assistant.answer_question(question)
    meta_note = (
        f"\n\n---\n*Response time: {result['response_time_ms']:.2f} ms · "
        f"Mode: {result['mode']} · "
        f"Status: {'Declined (unsupported)' if result['refused'] else 'Answered with citations'}*"
    )
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"] + meta_note})
    status = (
        f"Last query: {result['response_time_ms']:.2f} ms | "
        f"Sources: {len(result['sources'])} | "
        f"Refused: {result['refused']}"
    )
    return "", history, status


def handle_upload(files):
    if not files:
        return (
            "No files selected. Please upload `.pdf`, `.txt`, or `.md` files.",
            assistant.get_library_summary(),
            gr.update(choices=_doc_choices(False)),
            gr.update(choices=_doc_choices(True)),
        )

    messages = []
    for f in files:
        fpath = f if isinstance(f, str) else getattr(f, "name", str(f))
        ok, msg = assistant.load_file(fpath)
        prefix = "[LOADED]" if ok else "[REJECTED]"
        messages.append(f"{prefix} {msg}")

    docs = _doc_choices(False)
    default_doc = docs[0] if docs else None
    return (
        "\n".join(messages),
        assistant.get_library_summary(),
        gr.update(choices=docs, value=default_doc),
        gr.update(choices=_doc_choices(True), value="All Documents"),
    )


def handle_reset_samples():
    assistant.clear_documents()
    results = assistant.load_directory(SAMPLE_DOCS_DIR)
    msgs = [f"{'[LOADED]' if ok else '[REJECTED]'} {msg}" for _, ok, msg in results]
    docs = _doc_choices(False)
    default_doc = docs[0] if docs else None
    return (
        "\n".join(msgs) if msgs else "No sample documents found.",
        assistant.get_library_summary(),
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
    eval_md, eval_df = _load_eval_report()

    with gr.Blocks(title="AI Study & Knowledge Assistant") as demo:
        gr.Markdown(
            "# AI Study & Knowledge Assistant\n"
            "Ask questions over your uploaded course notes with **document and page references**, "
            "generate **summaries**, create **5 practice questions**, handle **missing info & invalid uploads**, "
            "and inspect the **20-question evaluation report**."
        )

        with gr.Tabs():
            # Tab 1: Chat Interface
            with gr.Tab("Chat Assistant"):
                chatbot = gr.Chatbot(height=430, label="Study Assistant Chat")
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask a question about the loaded course notes...",
                        label="Your Question",
                        scale=5,
                    )
                    send_btn = gr.Button("Ask", variant="primary", scale=1)
                with gr.Row():
                    clear_btn = gr.Button("Clear Chat")
                    status_box = gr.Textbox(
                        label="Query Telemetry",
                        value=f"Ready · {len(docs)} sample documents loaded · Mode: {assistant.mode}",
                        interactive=False,
                    )
                gr.Examples(
                    examples=[
                        "Who created Python and when was it first released?",
                        "What is the difference between precision and recall?",
                        "How do ACID properties and primary/foreign keys work together to ensure database integrity?",
                        "Compare overfitting in machine learning with database update anomalies in terms of data quality.",
                        "What is the boiling point of liquid nitrogen in Kelvin?",
                    ],
                    inputs=msg_box,
                    label="Example Questions (Direct, Multi-Passage, and Unsupported)",
                )

                send_btn.click(handle_chat, inputs=[msg_box, chatbot], outputs=[msg_box, chatbot, status_box])
                msg_box.submit(handle_chat, inputs=[msg_box, chatbot], outputs=[msg_box, chatbot, status_box])
                clear_btn.click(lambda: ([], "Chat cleared."), outputs=[chatbot, status_box])

            # Tab 2: Upload & Library
            with gr.Tab("Documents & Upload"):
                gr.Markdown(
                    "Upload additional course notes (`.pdf`, `.txt`, `.md`). "
                    "Invalid file types, empty files, unreadable files, and image-only PDFs are rejected gracefully."
                )
                upload_input = gr.File(
                    label="Upload Course Documents",
                    file_count="multiple",
                )
                with gr.Row():
                    upload_btn = gr.Button("Validate & Load Uploads", variant="primary")
                    reset_btn = gr.Button("Reset to 3 Sample Documents")
                upload_status = gr.Textbox(label="Upload Validation Log", lines=5, interactive=False)
                library_md = gr.Markdown(value=assistant.get_library_summary())

            # Tab 3: Document Summarizer
            with gr.Tab("Summarize Document"):
                gr.Markdown("Select a loaded document to generate a section-by-section summary with page references.")
                summary_dropdown = gr.Dropdown(
                    choices=docs,
                    value=default_doc,
                    label="Select Document",
                )
                summary_btn = gr.Button("Generate Summary", variant="primary")
                summary_out = gr.Markdown(label="Document Summary")
                summary_btn.click(handle_summarize, inputs=summary_dropdown, outputs=summary_out)

            # Tab 4: Practice Question Generator
            with gr.Tab("Practice Questions (5)"):
                gr.Markdown("Generate **five practice questions** with an answer key and page citations.")
                quiz_dropdown = gr.Dropdown(
                    choices=_doc_choices(True),
                    value="All Documents",
                    label="Select Scope",
                )
                quiz_btn = gr.Button("Generate 5 Practice Questions", variant="primary")
                quiz_out = gr.Markdown(label="Practice Questions & Answer Key")
                quiz_btn.click(handle_practice_questions, inputs=quiz_dropdown, outputs=quiz_out)

            # Tab 5: Evaluation Report
            with gr.Tab("20-Question Evaluation Report"):
                eval_report_md = gr.Markdown(value=eval_md)
                gr.Dataframe(value=eval_df, label="Detailed 20-Question Evaluation Log", interactive=False)

        upload_btn.click(
            handle_upload,
            inputs=upload_input,
            outputs=[upload_status, library_md, summary_dropdown, quiz_dropdown],
        )
        reset_btn.click(
            handle_reset_samples,
            outputs=[upload_status, library_md, summary_dropdown, quiz_dropdown],
        )

    return demo


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="AI Study & Knowledge Assistant")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio share link")
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()

    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
    )
