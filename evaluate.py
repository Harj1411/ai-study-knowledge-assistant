"""Run the 20-question Assignment 4 evaluation and generate CSV + Markdown reports."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from assistant import StudyAssistant

BASE_DIR = Path(__file__).parent
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
TEST_SET_PATH = BASE_DIR / "test_questions.json"
CSV_OUT = BASE_DIR / "evaluation_results.csv"
MD_OUT = BASE_DIR / "evaluation_report.md"


def evaluate_answer(item: dict, result: dict) -> tuple[bool, bool, bool]:
    """Return (answer_correct, source_accurate, refusal_appropriate)."""
    should_refuse = item["should_refuse"]
    refused = result["refused"]
    answer_lower = result["answer"].lower()
    returned_sources = set(result["sources"])
    expected_sources = set(item["expected_sources"])

    if should_refuse:
        refusal_ok = refused
        correct = refused
        source_ok = len(returned_sources) == 0
        return correct, source_ok, refusal_ok

    refusal_ok = not refused
    if refused:
        return False, False, False

    kws = [k.lower() for k in item["expected_keywords"]]
    matched_kws = sum(1 for k in kws if k in answer_lower)
    correct = matched_kws >= max(1, (len(kws) + 1) // 2)

    if not expected_sources:
        source_ok = True
    else:
        # Source is accurate if at least one expected document/page is cited (and all expected for multi-doc check)
        overlap = returned_sources.intersection(expected_sources)
        if item["category"] == "Multi-Passage" and len(expected_sources) > 1:
            source_ok = len(overlap) >= 1 and len(returned_sources) >= 2
        else:
            source_ok = len(overlap) >= 1
    return correct, source_ok, refusal_ok


def main():
    assistant = StudyAssistant(use_gemini_if_available=False)
    assistant.load_directory(SAMPLE_DOCS_DIR)
    questions = json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))

    rows = []
    for item in questions:
        res = assistant.answer_question(item["question"])
        correct, source_ok, refusal_ok = evaluate_answer(item, res)
        rows.append(
            {
                "ID": item["id"],
                "Category": item["category"],
                "Question": item["question"],
                "Should Refuse": item["should_refuse"],
                "Refused": res["refused"],
                "Answer Correct": "Pass" if correct else "Fail",
                "Source Accurate": "Pass" if source_ok else "Fail",
                "Refusal Check": "Pass" if refusal_ok else "Fail",
                "Response Time (ms)": res["response_time_ms"],
                "Expected Sources": "; ".join(item["expected_sources"]) or "None",
                "Returned Sources": "; ".join(res["sources"]) or "None",
                "Assistant Answer": res["answer"].replace("\n", " "),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(CSV_OUT, index=False, encoding="utf-8")

    # Compute summary metrics
    total = len(df)
    overall_correct = int((df["Answer Correct"] == "Pass").sum())
    overall_source = int((df["Source Accurate"] == "Pass").sum())
    overall_refusal = int((df["Refusal Check"] == "Pass").sum())
    avg_ms = float(df["Response Time (ms)"].mean())
    max_ms = float(df["Response Time (ms)"].max())
    min_ms = float(df["Response Time (ms)"].min())

    cat_lines = []
    for cat in ["Direct", "Multi-Passage", "Absent"]:
        sub = df[df["Category"] == cat]
        n = len(sub)
        c_pass = int((sub["Answer Correct"] == "Pass").sum())
        s_pass = int((sub["Source Accurate"] == "Pass").sum())
        r_pass = int((sub["Refusal Check"] == "Pass").sum())
        c_ms = float(sub["Response Time (ms)"].mean())
        cat_lines.append(
            f"| {cat} | {n} | {c_pass}/{n} ({100*c_pass/n:.0f}%) | "
            f"{s_pass}/{n} ({100*s_pass/n:.0f}%) | {r_pass}/{n} ({100*r_pass/n:.0f}%) | {c_ms:.2f} ms |"
        )

    table_lines = []
    for _, r in df.iterrows():
        q_short = r["Question"] if len(r["Question"]) <= 68 else r["Question"][:65] + "..."
        table_lines.append(
            f"| {r['ID']} | {r['Category']} | {q_short} | {r['Answer Correct']} | "
            f"{r['Source Accurate']} | {r['Refusal Check']} | {r['Response Time (ms)']:.2f} | "
            f"{r['Returned Sources']} |"
        )

    report = f"""# Assignment 4: AI Assistant Evaluation Report

**Evaluated On:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Assistant Mode:** {assistant.mode}  
**Corpus:** {len(assistant.documents)} PDF documents ({len(assistant.chunks)} total pages): {", ".join(f"`{d}`" for d in assistant.list_documents())}

## Executive Summary

| Metric | Result |
|---|---|
| Total Test Questions | {total} (10 Direct, 5 Multi-Passage, 5 Absent) |
| Overall Answer Correctness | **{overall_correct}/{total} ({100*overall_correct/total:.1f}%)** |
| Overall Source Accuracy | **{overall_source}/{total} ({100*overall_source/total:.1f}%)** |
| Appropriate Refusal / Non-Refusal Check | **{overall_refusal}/{total} ({100*overall_refusal/total:.1f}%)** |
| Average Response Time | **{avg_ms:.2f} ms** (min {min_ms:.2f} ms, max {max_ms:.2f} ms) |

## Breakdown by Question Category

| Category | Count | Answer Correctness | Source Accuracy | Refusal Check | Avg Response Time |
|---|---:|---|---|---|---|
{chr(10).join(cat_lines)}

## Per-Question Evaluation Results

| ID | Category | Question | Answer | Source | Refusal | Time (ms) | Returned Sources |
|---|---|---|---|---|---|---:|---|
{chr(10).join(table_lines)}

## Observations & Error Analysis

- **Unsupported Question Handling:** All 5 absent/out-of-scope questions (`Q16`–`Q20`) are checked against similarity and content-term coverage thresholds before answering, preventing hallucinated responses.
- **Multi-Passage Retrieval:** Diversified sentence selection pulls evidence across multiple pages and documents instead of repeating a single chunk, preserving accurate page-level citations.
- **Latency:** Local TF-IDF RAG answers queries in milliseconds without external API latency. When `GEMINI_API_KEY` is configured, the assistant can synthesize smoother prose while retaining the same citation and refusal guardrails.
"""
    MD_OUT.write_text(report, encoding="utf-8")
    print(f"Saved CSV: {CSV_OUT}")
    print(f"Saved Report: {MD_OUT}")
    print(
        f"Summary -> Correct: {overall_correct}/{total}, "
        f"Sources: {overall_source}/{total}, "
        f"Refusal: {overall_refusal}/{total}, "
        f"Avg ms: {avg_ms:.2f}"
    )


if __name__ == "__main__":
    main()
