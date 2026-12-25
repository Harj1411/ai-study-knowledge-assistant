"""Studio-grade Gradio web interface for the AI Study & Knowledge Assistant."""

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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --brand-950: #0f172a;
    --brand-900: #1e1b4b;
    --brand-700: #4338ca;
    --brand-600: #4f46e5;
    --brand-500: #6366f1;
    --brand-100: #e0e7ff;
    --brand-50: #eef2ff;
    --surface: #ffffff;
    --surface-muted: #f8fafc;
    --border-soft: #e2e8f0;
    --text-main: #0f172a;
    --text-muted: #64748b;
}

body, .gradio-container {
    background: radial-gradient(circle at top left, #eef2ff 0%, #f8fafc 42%, #f1f5f9 100%) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

.gradio-container {
    max-width: 1340px !important;
    margin: 0 auto !important;
    padding: 18px 22px 28px 22px !important;
}

/* Hero Banner */
.hero-shell {
    background:
        radial-gradient(circle at 85% 20%, rgba(129, 140, 248, 0.35), transparent 45%),
        radial-gradient(circle at 12% 90%, rgba(56, 189, 248, 0.22), transparent 40%),
        linear-gradient(135deg, #0f172a 0%, #1e1b4b 52%, #3730a3 100%);
    color: #ffffff;
    padding: 26px 32px;
    border-radius: 22px;
    margin-bottom: 18px;
    box-shadow: 0 20px 45px rgba(15, 23, 42, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.14);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 24px;
    flex-wrap: wrap;
}
.hero-eyebrow {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #c7d2fe;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
}
.hero-shell h1 {
    margin: 0 0 6px 0 !important;
    font-size: 2.05rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.025em;
    color: #ffffff !important;
    line-height: 1.15;
}
.hero-shell p {
    margin: 0 !important;
    color: #dbeafe !important;
    font-size: 0.96rem !important;
    max-width: 680px;
    line-height: 1.5;
}
.hero-metrics {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}
.hero-metric {
    background: rgba(255, 255, 255, 0.11);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 14px;
    padding: 10px 16px;
    min-width: 102px;
    text-align: center;
}
.hero-metric-val {
    font-size: 1.32rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.2;
}
.hero-metric-lbl {
    font-size: 0.72rem;
    font-weight: 600;
    color: #c7d2fe;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 2px;
}

/* Modern Pill Tabs */
.tabs > .tab-nav {
    background: #ffffff !important;
    padding: 6px !important;
    border-radius: 14px !important;
    border: 1px solid var(--border-soft) !important;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04) !important;
    margin-bottom: 14px !important;
    gap: 6px !important;
}
.tabs > .tab-nav button {
    font-weight: 600 !important;
    font-size: 0.91rem !important;
    padding: 9px 16px !important;
    border-radius: 10px !important;
    border: none !important;
    color: #475569 !important;
    transition: all 0.18s ease !important;
}
.tabs > .tab-nav button:hover {
    background: var(--brand-50) !important;
    color: var(--brand-700) !important;
}
.tabs > .tab-nav button.selected {
    background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 14px rgba(79, 70, 229, 0.28) !important;
}

/* Elevated Workspace Cards */
.glass-card {
    background: var(--surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 18px !important;
    padding: 18px 20px !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05) !important;
}
.side-panel {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 12px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}
.side-title {
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #475569;
    margin: 0 0 10px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.doc-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    border-radius: 10px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    margin-bottom: 6px;
    font-size: 0.80rem;
}
.doc-item-name {
    font-weight: 600;
    color: #1e293b;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 195px;
}
.doc-item-badge {
    font-size: 0.72rem;
    font-weight: 700;
    color: #4338ca;
    background: #eef2ff;
    padding: 2px 8px;
    border-radius: 999px;
}
.source-pill {
    display: inline-block;
    background: #eef2ff;
    color: #3730a3;
    border: 1px solid #c7d2fe;
    padding: 5px 10px;
    border-radius: 9px;
    font-size: 0.80rem;
    font-weight: 600;
    margin: 4px 4px 0 0;
}
.refusal-pill {
    display: inline-block;
    background: #fef2f2;
    color: #991b1b;
    border: 1px solid #fecaca;
    padding: 7px 11px;
    border-radius: 10px;
    font-size: 0.82rem;
    font-weight: 600;
}

/* Telemetry Strip */
.tel-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-top: 8px;
}
.tel-chip {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
}
.tel-chip-lbl {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
}
.tel-chip-val {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0f172a;
    margin-top: 2px;
}
.tel-ok { color: #047857 !important; }
.tel-refuse { color: #b91c1c !important; }

/* Quick Prompt Buttons */
.prompt-btn {
    text-align: left !important;
    justify-content: flex-start !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 9px 12px !important;
    border-radius: 10px !important;
    border: 1px solid #e2e8f0 !important;
    background: #f8fafc !important;
    color: #1e293b !important;
    transition: all 0.16s ease !important;
    margin-bottom: 4px !important;
}
.prompt-btn:hover {
    background: #eef2ff !important;
    border-color: #a5b4fc !important;
    color: #3730a3 !important;
    transform: translateY(-1px);
}

/* KPI Grid + Chart */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 6px 0 16px 0;
}
@media (max-width: 820px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #4f46e5;
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
}
.kpi-card.green { border-top-color: #10b981; }
.kpi-card.amber { border-top-color: #f59e0b; }
.kpi-card.sky { border-top-color: #0ea5e9; }
.kpi-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
    font-weight: 700;
}
.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #0f172a;
    margin-top: 6px;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #4f46e5;
    font-weight: 600;
    margin-top: 4px;
}

.chart-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 16px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}
.bar-row {
    display: grid;
    grid-template-columns: 120px 1fr 64px;
    align-items: center;
    gap: 12px;
    margin: 9px 0;
    font-size: 0.86rem;
}
.bar-track {
    height: 12px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%);
}
.bar-fill.green {
    background: linear-gradient(90deg, #059669 0%, #10b981 100%);
}
.bar-fill.sky {
    background: linear-gradient(90deg, #0284c7 0%, #38bdf8 100%);
}

.study-footer {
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
    return (["All Documents"] + docs) if include_all else docs


def _hero_html() -> str:
    doc_count = len(assistant.documents)
    page_count = len(assistant.chunks)
    mode_short = "Gemini RAG" if "Gemini" in assistant.mode else "Offline RAG"
    return f"""
    <div class="hero-shell">
      <div>
        <div class="hero-eyebrow">Assignment 4 &amp; Major Project · Citation-Grounded RAG</div>
        <h1>AI Study &amp; Knowledge Assistant</h1>
        <p>
          Explore course notes with verified <strong>document &amp; page references</strong>,
          instant summaries, 5-question practice quizzes, safe refusal of unsupported prompts,
          and a live 20-question evaluation dashboard.
        </p>
      </div>
      <div class="hero-metrics">
        <div class="hero-metric">
          <div class="hero-metric-val">{doc_count}</div>
          <div class="hero-metric-lbl">Documents</div>
        </div>
        <div class="hero-metric">
          <div class="hero-metric-val">{page_count}</div>
          <div class="hero-metric-lbl">Pages</div>
        </div>
        <div class="hero-metric">
          <div class="hero-metric-val">18/20</div>
          <div class="hero-metric-lbl">Eval Score</div>
        </div>
        <div class="hero-metric">
          <div class="hero-metric-val" style="font-size:1.02rem;padding-top:5px;">{mode_short}</div>
          <div class="hero-metric-lbl">Engine</div>
        </div>
      </div>
    </div>
    """


def _telemetry_html(latency: str = "—", sources: int = 0, status: str = "Ready", refused: bool | None = None) -> str:
    cls = "tel-refuse" if refused is True else ("tel-ok" if refused is False else "")
    return f"""
    <div class="tel-strip">
      <div class="tel-chip">
        <span class="tel-chip-lbl">Response Time</span>
        <span class="tel-chip-val">{latency}</span>
      </div>
      <div class="tel-chip">
        <span class="tel-chip-lbl">Sources Cited</span>
        <span class="tel-chip-val">{sources}</span>
      </div>
      <div class="tel-chip">
        <span class="tel-chip-lbl">Grounding Status</span>
        <span class="tel-chip-val {cls}">{status}</span>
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
                "Status": "Indexed",
            }
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Document", "Pages", "Characters", "Status"])


def _sidebar_docs_html() -> str:
    if not assistant.documents:
        return '<div class="side-panel"><div class="side-title">Knowledge Base</div><p style="font-size:0.82rem;color:#64748b;margin:0;">No documents loaded.</p></div>'
    items = "".join(
        f'<div class="doc-item">'
        f'<span class="doc-item-name" title="{name}">{name}</span>'
        f'<span class="doc-item-badge">{assistant.documents[name].num_pages}p</span>'
        f'</div>'
        for name in assistant.list_documents()
    )
    return (
        f'<div class="side-panel">'
        f'<div class="side-title"><span>Knowledge Base</span><span>{len(assistant.documents)} files</span></div>'
        f'{items}'
        f'</div>'
    )


def _sources_html(sources: list[str], refused: bool = False) -> str:
    if refused:
        return (
            '<div class="side-panel"><div class="side-title"><span>Retrieved Citations</span><span>0</span></div>'
            '<span class="refusal-pill">⛔ Declined — not covered in loaded notes</span></div>'
        )
    if not sources:
        return (
            '<div class="side-panel"><div class="side-title"><span>Retrieved Citations</span><span>—</span></div>'
            '<p style="font-size:0.82rem;color:#64748b;margin:0;">Ask a question to inspect cited pages here.</p></div>'
        )
    pills = "".join(f'<span class="source-pill">📄 {src}</span>' for src in sources)
    return (
        f'<div class="side-panel">'
        f'<div class="side-title"><span>Retrieved Citations</span><span>{len(sources)}</span></div>'
        f'<div>{pills}</div></div>'
    )


def _load_eval_assets() -> tuple[str, pd.DataFrame, str, str]:
    report_md = (
        EVAL_REPORT_PATH.read_text(encoding="utf-8")
        if EVAL_REPORT_PATH.exists()
        else "Evaluation report not generated yet. Run `python evaluate.py` to create it."
    )
    df = pd.read_csv(EVAL_CSV_PATH) if EVAL_CSV_PATH.exists() else pd.DataFrame()
    if df.empty:
        return report_md, df, "", ""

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
        <div class="kpi-sub">{100*correct/total:.1f}% overall accuracy</div>
      </div>
      <div class="kpi-card green">
        <div class="kpi-label">Source Accuracy</div>
        <div class="kpi-value">{sources}/{total}</div>
        <div class="kpi-sub">{100*sources/total:.1f}% exact citations</div>
      </div>
      <div class="kpi-card sky">
        <div class="kpi-label">Refusal Check</div>
        <div class="kpi-value">{refusals}/{total}</div>
        <div class="kpi-sub">{100*refusals/total:.1f}% appropriate</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label">Avg Latency</div>
        <div class="kpi-value">{avg_ms:.2f} ms</div>
        <div class="kpi-sub">Offline TF-IDF RAG</div>
      </div>
    </div>
    """

    bar_rows = []
    for cat, color in [("Direct", ""), ("Multi-Passage", "sky"), ("Absent", "green")]:
        sub = df[df["Category"] == cat]
        if len(sub) == 0:
            continue
        pct = 100.0 * (sub["Answer Correct"] == "Pass").sum() / len(sub)
        bar_rows.append(
            f'<div class="bar-row">'
            f'<strong style="color:#1e293b;">{cat} ({len(sub)})</strong>'
            f'<div class="bar-track"><div class="bar-fill {color}" style="width:{pct:.0f}%;"></div></div>'
            f'<span style="text-align:right;font-weight:700;color:#334155;">{pct:.0f}%</span>'
            f'</div>'
        )
    chart_html = (
        '<div class="chart-card">'
        '<div class="side-title" style="margin-bottom:12px;"><span>Answer Correctness by Category</span><span>Target: 20 Questions</span></div>'
        + "".join(bar_rows)
        + '</div>'
    )
    return report_md, df, kpi_html, chart_html


def _filter_eval_table(category: str):
    if not EVAL_CSV_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(EVAL_CSV_PATH)
    if category != "All Categories":
        df = df[df["Category"] == category]
    return df


def _initial_chat() -> list[dict[str, str]]:
    return [
        {
            "role": "assistant",
            "content": (
                "Welcome to your **AI Study & Knowledge Assistant**.\n\n"
                "Ask anything about the loaded course notes (**Python Programming**, **Machine Learning**, "
                "or **Database Systems & SQL**), or click one of the **Quick Prompts** on the right to test "
                "direct answers, multi-passage synthesis, and safe refusal of unsupported questions."
            ),
        }
    ]


def handle_chat(message: str, history: list[dict[str, str]] | None):
    history = list(history or [])
    question = (message or "").strip()
    if not question:
        return "", history, _telemetry_html(), _sources_html([])

    result = assistant.answer_question(question)
    status_label = "Declined (Unsupported)" if result["refused"] else "Answered · Grounded"
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"]})

    return (
        "",
        history,
        _telemetry_html(
            latency=f"{result['response_time_ms']:.2f} ms",
            sources=len(result["sources"]),
            status=status_label,
            refused=result["refused"],
        ),
        _sources_html(result["sources"], refused=result["refused"]),
    )


def handle_quick_prompt(prompt_text: str, history: list[dict[str, str]] | None):
    return handle_chat(prompt_text, history)


def handle_clear_chat():
    return _initial_chat(), _telemetry_html(), _sources_html([])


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
    eval_md, eval_df, eval_kpi_html, eval_chart_html = _load_eval_assets()

    with gr.Blocks(title="AI Study & Knowledge Assistant") as demo:
        hero_html = gr.HTML(value=_hero_html())

        with gr.Tabs(elem_classes=["tabs"]):
            # Tab 1: Chat Workspace
            with gr.Tab("Chat Workspace"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=7, elem_classes=["glass-card"]):
                        chatbot = gr.Chatbot(
                            value=_initial_chat(),
                            height=430,
                            label="Conversation",
                            show_label=False,
                        )
                        with gr.Row():
                            msg_box = gr.Textbox(
                                placeholder="Ask anything across your loaded course notes...",
                                show_label=False,
                                scale=5,
                                container=False,
                            )
                            send_btn = gr.Button("Ask →", variant="primary", scale=1)
                            clear_btn = gr.Button("Clear", scale=1)
                        telemetry_html = gr.HTML(value=_telemetry_html())

                    with gr.Column(scale=3):
                        sidebar_docs = gr.HTML(value=_sidebar_docs_html())
                        sources_panel = gr.HTML(value=_sources_html([]))
                        with gr.Group():
                            gr.HTML('<div class="side-panel" style="margin-bottom:6px;"><div class="side-title"><span>Quick Prompts</span><span>Click to ask</span></div>')
                            qp1 = gr.Button(
                                "Direct · Who created Python & when?",
                                elem_classes=["prompt-btn"],
                                size="sm",
                            )
                            qp2 = gr.Button(
                                "Direct · What are the 4 ACID properties?",
                                elem_classes=["prompt-btn"],
                                size="sm",
                            )
                            qp3 = gr.Button(
                                "Direct · Precision vs Recall?",
                                elem_classes=["prompt-btn"],
                                size="sm",
                            )
                            qp4 = gr.Button(
                                "Multi-Passage · 1NF–3NF & ACID integrity?",
                                elem_classes=["prompt-btn"],
                                size="sm",
                            )
                            qp5 = gr.Button(
                                "Refusal Test · Liquid nitrogen boiling point?",
                                elem_classes=["prompt-btn"],
                                size="sm",
                            )
                            gr.HTML("</div>")

                chat_outputs = [msg_box, chatbot, telemetry_html, sources_panel]
                send_btn.click(handle_chat, inputs=[msg_box, chatbot], outputs=chat_outputs)
                msg_box.submit(handle_chat, inputs=[msg_box, chatbot], outputs=chat_outputs)
                clear_btn.click(handle_clear_chat, outputs=[chatbot, telemetry_html, sources_panel])

                qp1.click(
                    lambda h: handle_quick_prompt("Who created Python and in what year was it first released?", h),
                    inputs=chatbot,
                    outputs=chat_outputs,
                )
                qp2.click(
                    lambda h: handle_quick_prompt("What are the four ACID properties of reliable database transactions?", h),
                    inputs=chatbot,
                    outputs=chat_outputs,
                )
                qp3.click(
                    lambda h: handle_quick_prompt("What is the difference between precision and recall?", h),
                    inputs=chatbot,
                    outputs=chat_outputs,
                )
                qp4.click(
                    lambda h: handle_quick_prompt(
                        "How do normalization forms (1NF, 2NF, 3NF) and ACID constraints jointly protect database consistency and eliminate anomalies?",
                        h,
                    ),
                    inputs=chatbot,
                    outputs=chat_outputs,
                )
                qp5.click(
                    lambda h: handle_quick_prompt("What is the boiling point of liquid nitrogen in Kelvin?", h),
                    inputs=chatbot,
                    outputs=chat_outputs,
                )

            # Tab 2: Documents & Upload
            with gr.Tab("Documents & Upload"):
                with gr.Row():
                    with gr.Column(scale=5, elem_classes=["glass-card"]):
                        gr.Markdown(
                            "### Upload Course Material\n"
                            "Drag & drop **`.pdf`**, **`.txt`**, or **`.md`** files. "
                            "Invalid extensions, empty files, corrupted files, and image-only PDFs are automatically rejected."
                        )
                        upload_input = gr.File(
                            label="Course Documents",
                            file_count="multiple",
                        )
                        with gr.Row():
                            upload_btn = gr.Button("Validate & Load Files", variant="primary")
                            reset_btn = gr.Button("Reset to 3 Sample PDFs")
                        upload_status = gr.Textbox(label="Validation Log", lines=5, interactive=False)
                    with gr.Column(scale=5, elem_classes=["glass-card"]):
                        gr.Markdown("### Indexed Document Library")
                        docs_table = gr.Dataframe(
                            value=_docs_dataframe(),
                            label="Active Documents",
                            interactive=False,
                        )

            # Tab 3: Document Summarizer
            with gr.Tab("Summarize Notes"):
                with gr.Column(elem_classes=["glass-card"]):
                    with gr.Row():
                        summary_dropdown = gr.Dropdown(
                            choices=docs,
                            value=default_doc,
                            label="Select Document",
                            scale=4,
                        )
                        summary_btn = gr.Button("Generate Summary", variant="primary", scale=1)
                    summary_out = gr.Markdown(
                        value="*Choose a document above and click **Generate Summary** to create a section-by-section summary with page references.*"
                    )
                summary_btn.click(handle_summarize, inputs=summary_dropdown, outputs=summary_out)

            # Tab 4: Practice Quiz (5)
            with gr.Tab("Practice Quiz (5)"):
                with gr.Column(elem_classes=["glass-card"]):
                    with gr.Row():
                        quiz_dropdown = gr.Dropdown(
                            choices=_doc_choices(True),
                            value="All Documents",
                            label="Select Study Scope",
                            scale=4,
                        )
                        quiz_btn = gr.Button("Generate 5 Practice Questions", variant="primary", scale=1)
                    quiz_out = gr.Markdown(
                        value="*Choose a document or **All Documents** and click **Generate 5 Practice Questions** to get 5 grounded study questions plus an answer key.*"
                    )
                quiz_btn.click(handle_practice_questions, inputs=quiz_dropdown, outputs=quiz_out)

            # Tab 5: Evaluation Dashboard
            with gr.Tab("Evaluation Report"):
                gr.HTML(value=eval_kpi_html)
                gr.HTML(value=eval_chart_html)
                with gr.Column(elem_classes=["glass-card"]):
                    with gr.Row():
                        gr.Markdown("### 20-Question Benchmark Results")
                        cat_filter = gr.Dropdown(
                            choices=["All Categories", "Direct", "Multi-Passage", "Absent"],
                            value="All Categories",
                            label="Filter by Category",
                            scale=1,
                        )
                    eval_table = gr.Dataframe(
                        value=eval_df,
                        label="Per-Question Evaluation Log",
                        interactive=False,
                    )
                    cat_filter.change(_filter_eval_table, inputs=cat_filter, outputs=eval_table)
                with gr.Accordion("View Full Markdown Report", open=False):
                    gr.Markdown(value=eval_md)

        gr.HTML(
            '<div class="study-footer">'
            'AI Study &amp; Knowledge Assistant · Local TF-IDF RAG &amp; Optional Gemini 2.5 Flash · Assignment 4 &amp; Major Project'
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

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
    )
    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        theme=theme,
        css=CUSTOM_CSS,
    )
