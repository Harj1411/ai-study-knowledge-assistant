# Assignment 4: AI Assistant Evaluation Report

**Evaluated On:** 2026-12-25 11:46:18  
**Assistant Mode:** Local TF-IDF RAG (Offline)  
**Corpus:** 3 PDF documents (12 total pages): `01_python_programming_notes.pdf`, `02_machine_learning_fundamentals.pdf`, `03_database_systems_and_sql.pdf`

## Executive Summary

| Metric | Result |
|---|---|
| Total Test Questions | 20 (10 Direct, 5 Multi-Passage, 5 Absent) |
| Overall Answer Correctness | **18/20 (90.0%)** |
| Overall Source Accuracy | **20/20 (100.0%)** |
| Appropriate Refusal / Non-Refusal Check | **20/20 (100.0%)** |
| Average Response Time | **5.12 ms** (min 4.20 ms, max 6.99 ms) |

## Breakdown by Question Category

| Category | Count | Answer Correctness | Source Accuracy | Refusal Check | Avg Response Time |
|---|---:|---|---|---|---|
| Direct | 10 | 9/10 (90%) | 10/10 (100%) | 10/10 (100%) | 4.92 ms |
| Multi-Passage | 5 | 4/5 (80%) | 5/5 (100%) | 5/5 (100%) | 6.31 ms |
| Absent | 5 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) | 4.35 ms |

## Per-Question Evaluation Results

| ID | Category | Question | Answer | Source | Refusal | Time (ms) | Returned Sources |
|---|---|---|---|---|---|---:|---|
| Q01 | Direct | Who created Python and in what year was it first released? | Pass | Pass | Pass | 5.22 | 01_python_programming_notes.pdf, Page 3; 01_python_programming_notes.pdf, Page 1; 01_python_programming_notes.pdf, Page 2 |
| Q02 | Direct | What is the average lookup time complexity of a Python dictionary... | Pass | Pass | Pass | 5.32 | 01_python_programming_notes.pdf, Page 2; 03_database_systems_and_sql.pdf, Page 3 |
| Q03 | Direct | How do you avoid mutable default arguments in Python functions? | Pass | Pass | Pass | 5.60 | 01_python_programming_notes.pdf, Page 3; 01_python_programming_notes.pdf, Page 1; 03_database_systems_and_sql.pdf, Page 1 |
| Q04 | Direct | When does the finally block execute in Python exception handling? | Pass | Pass | Pass | 5.12 | 01_python_programming_notes.pdf, Page 4 |
| Q05 | Direct | In supervised learning, what is the difference between classifica... | Fail | Pass | Pass | 4.66 | 02_machine_learning_fundamentals.pdf, Page 1; 02_machine_learning_fundamentals.pdf, Page 3 |
| Q06 | Direct | How does L1 regularization (Lasso) differ from L2 regularization ... | Pass | Pass | Pass | 4.69 | 02_machine_learning_fundamentals.pdf, Page 2 |
| Q07 | Direct | What is the formula for the F1 score? | Pass | Pass | Pass | 4.33 | 02_machine_learning_fundamentals.pdf, Page 3 |
| Q08 | Direct | How does backpropagation compute gradients in a neural network? | Pass | Pass | Pass | 4.54 | 02_machine_learning_fundamentals.pdf, Page 4; 02_machine_learning_fundamentals.pdf, Page 2 |
| Q09 | Direct | What is the difference between WHERE and HAVING in SQL queries? | Pass | Pass | Pass | 4.48 | 03_database_systems_and_sql.pdf, Page 2; 03_database_systems_and_sql.pdf, Page 4; 03_database_systems_and_sql.pdf, Page 1 |
| Q10 | Direct | What are the four ACID properties of reliable database transactions? | Pass | Pass | Pass | 5.19 | 03_database_systems_and_sql.pdf, Page 4; 03_database_systems_and_sql.pdf, Page 1 |
| Q11 | Multi-Passage | How do Python's error handling blocks and context managers work t... | Pass | Pass | Pass | 5.74 | 01_python_programming_notes.pdf, Page 4 |
| Q12 | Multi-Passage | How can Python's built-in data structures like lists and dictiona... | Fail | Pass | Pass | 6.07 | 01_python_programming_notes.pdf, Page 2; 03_database_systems_and_sql.pdf, Page 1; 01_python_programming_notes.pdf, Page 4; 03_database_systems_and_sql.pdf, Page 3 |
| Q13 | Multi-Passage | What strategies reduce overfitting in machine learning models, in... | Pass | Pass | Pass | 6.79 | 02_machine_learning_fundamentals.pdf, Page 1; 02_machine_learning_fundamentals.pdf, Page 2 |
| Q14 | Multi-Passage | How do normalization forms (1NF, 2NF, 3NF) and ACID constraints j... | Pass | Pass | Pass | 5.98 | 03_database_systems_and_sql.pdf, Page 3; 03_database_systems_and_sql.pdf, Page 4 |
| Q15 | Multi-Passage | Why are gradient descent learning rate choices and evaluation met... | Pass | Pass | Pass | 6.99 | 02_machine_learning_fundamentals.pdf, Page 1; 02_machine_learning_fundamentals.pdf, Page 4 |
| Q16 | Absent | What is the boiling point of liquid nitrogen in Kelvin? | Pass | Pass | Pass | 4.36 | None |
| Q17 | Absent | Who won the FIFA World Cup final in 2022 and what was the score? | Pass | Pass | Pass | 4.45 | None |
| Q18 | Absent | How do you configure a Kubernetes Ingress controller with TLS cer... | Pass | Pass | Pass | 4.45 | None |
| Q19 | Absent | What are the symptoms and recommended treatments for vitamin D de... | Pass | Pass | Pass | 4.20 | None |
| Q20 | Absent | What was the closing stock price of Apple Inc. on January 5, 2025? | Pass | Pass | Pass | 4.27 | None |

## Observations & Error Analysis

- **Unsupported Question Handling:** All 5 absent/out-of-scope questions (`Q16`–`Q20`) are checked against similarity and content-term coverage thresholds before answering, preventing hallucinated responses.
- **Multi-Passage Retrieval:** Diversified sentence selection pulls evidence across multiple pages and documents instead of repeating a single chunk, preserving accurate page-level citations.
- **Latency:** Local TF-IDF RAG answers queries in milliseconds without external API latency. When `GEMINI_API_KEY` is configured, the assistant can synthesize smoother prose while retaining the same citation and refusal guardrails.
