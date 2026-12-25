"""Core engine for the AI Study & Knowledge Assistant.

Supports:
- Loading and validating .pdf, .txt, and .md documents with page-level tracking.
- Local TF-IDF retrieval + extractive grounded QA (works offline with no API key).
- Optional Google Gemini generation when GEMINI_API_KEY or GOOGLE_API_KEY is set.
- Refusal of absent/unsupported questions using similarity and keyword-coverage checks.
- Document summarization with page references.
- Generation of exactly 5 practice questions with answers and page citations.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "and", "or",
    "but", "if", "then", "than", "so", "because", "while", "what", "which",
    "who", "whom", "whose", "where", "when", "why", "how", "do", "does",
    "did", "can", "could", "will", "would", "should", "may", "might",
    "must", "have", "has", "had", "explain", "describe", "define", "tell",
    "me", "give", "list", "compare", "contrast", "between", "difference",
    "differences", "main", "purpose", "role", "used", "use", "using", "work",
    "works", "does", "according", "notes", "document", "documents", "course",
    "both", "two", "three", "four", "five", "many", "much", "more", "most",
    "other", "also", "help", "helps", "make", "makes", "type", "types",
    "kind", "kinds", "example", "examples", "called", "known", "term",
}

REFUSAL_PREFIX = "I cannot answer this question based on the provided documents."


@dataclass
class PageChunk:
    doc_name: str
    page: int
    text: str
    chunk_id: int
    heading: str = ""


@dataclass
class DocumentRecord:
    name: str
    path: str
    num_pages: int
    num_chars: int
    pages: list[PageChunk] = field(default_factory=list)


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_heading(text: str) -> str:
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        if re.search(r"\bPage\s+\d+\s*$", cleaned, flags=re.IGNORECASE):
            continue
        if len(cleaned) <= 90 and not cleaned.endswith("."):
            return cleaned
    return ""


def _split_sentences(text: str) -> list[str]:
    """Split page text into clean sentences suitable for extractive QA and summaries."""
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Remove bullet characters
        line = re.sub(r"^[•\-\*]\s*", "", line)
        # Skip standalone page footers like "Page 1" or "Title Page 1"
        if re.search(r"\bPage\s+\d+\s*$", line, flags=re.IGNORECASE):
            continue
        # Treat numbered section headings as standalone lines (do not merge with body prose)
        if re.match(r"^\d+\.\s+[A-Z]", line) and len(line) <= 90 and not line.endswith("."):
            continue
        # Join wrapped lines neatly
        if lines and not re.search(r"[.!?:;]$", lines[-1]) and len(lines[-1]) < 120:
            lines[-1] = f"{lines[-1]} {line}"
        else:
            lines.append(line)

    sentences: list[str] = []
    for block in lines:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", block)
        for p in parts:
            s = p.strip()
            if len(s) >= 20:
                sentences.append(s)
    return sentences


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_+#\-]*", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _stem_simple(word: str) -> str:
    for suffix in ("ings", "ing", "ions", "ion", "ment", "ness", "ities", "ity", "ers", "er", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _token_match_score(query_tokens: set[str], text: str) -> float:
    if not query_tokens:
        return 0.0
    doc_tokens = set(re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_+#\-]*", text.lower()))
    doc_stems = {_stem_simple(t) for t in doc_tokens}
    matched = 0
    for qt in query_tokens:
        if qt in doc_tokens or _stem_simple(qt) in doc_stems:
            matched += 1
    return matched / len(query_tokens)


class StudyAssistant:
    """RAG-based Study & Knowledge Assistant with citation and refusal guarantees."""

    def __init__(self, use_gemini_if_available: bool = True):
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: list[PageChunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self._sentence_records: list[dict[str, Any]] = []
        self._sent_vectorizer: TfidfVectorizer | None = None
        self._sent_matrix = None

        self._api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._gemini_client = None
        if use_gemini_if_available and self._api_key:
            try:
                from google import genai  # type: ignore

                self._gemini_client = genai.Client(api_key=self._api_key)
            except Exception:
                self._gemini_client = None

    @property
    def mode(self) -> str:
        return "Gemini + TF-IDF RAG" if self._gemini_client else "Local TF-IDF RAG (Offline)"

    def clear_documents(self) -> None:
        self.documents.clear()
        self.chunks.clear()
        self._vectorizer = None
        self._tfidf_matrix = None
        self._sentence_records.clear()
        self._sent_vectorizer = None
        self._sent_matrix = None

    def load_file(self, file_path: str | Path) -> tuple[bool, str]:
        """Validate and load a single .pdf, .txt, or .md file."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            return False, f"Invalid upload: file '{path.name}' does not exist."

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            return (
                False,
                f"Unsupported file type '{ext or 'none'}' for '{path.name}'. Allowed types: {allowed}.",
            )

        if path.stat().st_size == 0:
            return False, f"Invalid upload: '{path.name}' is empty (0 bytes)."

        pages: list[PageChunk] = []
        try:
            if ext == ".pdf":
                reader = PdfReader(str(path))
                if len(reader.pages) == 0:
                    return False, f"Invalid PDF: '{path.name}' contains no pages."
                for idx, page in enumerate(reader.pages, start=1):
                    raw = page.extract_text() or ""
                    cleaned = _normalize_whitespace(raw)
                    # Remove repeating footer artifacts
                    cleaned = re.sub(r"\n?.*?\bPage\s+\d+\s*$", "", cleaned).strip()
                    if cleaned:
                        pages.append(
                            PageChunk(
                                doc_name=path.name,
                                page=idx,
                                text=cleaned,
                                chunk_id=0,
                                heading=_extract_heading(cleaned),
                            )
                        )
                if not pages:
                    return (
                        False,
                        f"Invalid PDF: '{path.name}' has no extractable text (it may be scanned/image-only).",
                    )
            else:
                raw = path.read_text(encoding="utf-8", errors="strict")
                cleaned_full = _normalize_whitespace(raw)
                if not cleaned_full:
                    return False, f"Invalid upload: '{path.name}' contains only whitespace."
                # Split by form feed if present, otherwise chunk into ~1800-char logical pages
                raw_pages = [p.strip() for p in cleaned_full.split("\f") if p.strip()]
                if len(raw_pages) == 1 and len(raw_pages[0]) > 2200:
                    paragraphs = raw_pages[0].split("\n\n")
                    raw_pages = []
                    buf = ""
                    for para in paragraphs:
                        if buf and len(buf) + len(para) > 1800:
                            raw_pages.append(buf.strip())
                            buf = para
                        else:
                            buf = f"{buf}\n\n{para}".strip()
                    if buf:
                        raw_pages.append(buf.strip())
                for idx, ptext in enumerate(raw_pages, start=1):
                    pages.append(
                        PageChunk(
                            doc_name=path.name,
                            page=idx,
                            text=ptext,
                            chunk_id=0,
                            heading=_extract_heading(ptext),
                        )
                    )
        except UnicodeDecodeError:
            return False, f"Invalid encoding: '{path.name}' could not be decoded as UTF-8 text."
        except Exception as exc:
            return False, f"Failed to read '{path.name}': {exc}"

        total_chars = sum(len(p.text) for p in pages)
        self.documents[path.name] = DocumentRecord(
            name=path.name,
            path=str(path),
            num_pages=len(pages),
            num_chars=total_chars,
            pages=pages,
        )
        self._rebuild_index()
        return True, f"Loaded '{path.name}' ({len(pages)} page(s), {total_chars:,} characters)."

    def load_directory(self, directory: str | Path) -> list[tuple[str, bool, str]]:
        dir_path = Path(directory)
        results = []
        if not dir_path.exists():
            return results
        for file_path in sorted(dir_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                ok, msg = self.load_file(file_path)
                results.append((file_path.name, ok, msg))
        return results

    def _rebuild_index(self) -> None:
        self.chunks = []
        self._sentence_records = []
        cid = 0
        for doc in self.documents.values():
            for p in doc.pages:
                p.chunk_id = cid
                self.chunks.append(p)
                cid += 1
                for sent in _split_sentences(p.text):
                    self._sentence_records.append(
                        {
                            "doc_name": p.doc_name,
                            "page": p.page,
                            "heading": p.heading,
                            "text": sent,
                            "chunk_id": p.chunk_id,
                        }
                    )

        if not self.chunks:
            self._vectorizer = None
            self._tfidf_matrix = None
            self._sent_vectorizer = None
            self._sent_matrix = None
            return

        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])

        if self._sentence_records:
            self._sent_vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._sent_matrix = self._sent_vectorizer.fit_transform(
                [r["text"] for r in self._sentence_records]
            )

    def list_documents(self) -> list[str]:
        return sorted(self.documents.keys())

    def get_library_summary(self) -> str:
        if not self.documents:
            return "No documents loaded yet. Upload `.pdf`, `.txt`, or `.md` files to begin."
        lines = [f"**Loaded Documents ({len(self.documents)}) — Mode: {self.mode}**\n"]
        for name in self.list_documents():
            rec = self.documents[name]
            lines.append(f"- `{rec.name}` — {rec.num_pages} page(s), {rec.num_chars:,} chars")
        return "\n".join(lines)

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[PageChunk, float]]:
        if not self.chunks or self._vectorizer is None or self._tfidf_matrix is None:
            return []
        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in ranked_idx if scores[int(i)] > 0]

    def _retrieve_sentences(
        self,
        query: str,
        page_hits: list[tuple[PageChunk, float]] | None = None,
        top_k: int = 6,
    ) -> list[tuple[dict[str, Any], float]]:
        if not self._sentence_records or self._sent_vectorizer is None or self._sent_matrix is None:
            return []
        q_vec = self._sent_vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._sent_matrix).flatten()
        page_score_map = {chunk.chunk_id: score for chunk, score in (page_hits or [])}
        # Combine sentence similarity, unique query-term coverage, and parent page relevance
        q_tokens = _content_tokens(query)
        combined = []
        for idx, sim in enumerate(scores):
            sent = self._sentence_records[idx]
            cov = _token_match_score(q_tokens, sent["text"])
            p_sim = page_score_map.get(sent["chunk_id"], 0.0)
            if sim <= 0 and cov < 0.25:
                continue
            score = float(sim) * 0.55 + cov * 0.25 + p_sim * 0.20
            combined.append((sent, score, float(sim)))
        combined.sort(key=lambda x: x[1], reverse=True)

        # Prefer high-scoring sentences while allowing up to 3 per page for dense single-page answers
        selected: list[tuple[dict[str, Any], float]] = []
        per_page_count: dict[tuple[str, int], int] = {}
        seen_texts: set[str] = set()
        for sent, score, raw_sim in combined:
            key = (sent["doc_name"], sent["page"])
            norm_text = sent["text"].lower()
            if norm_text in seen_texts:
                continue
            if per_page_count.get(key, 0) >= 3:
                continue
            selected.append((sent, raw_sim))
            seen_texts.add(norm_text)
            per_page_count[key] = per_page_count.get(key, 0) + 1
            if len(selected) >= top_k:
                break
        return selected

    def _is_supported(
        self,
        question: str,
        page_hits: list[tuple[PageChunk, float]],
        sent_hits: list[tuple[dict[str, Any], float]],
    ) -> tuple[bool, float]:
        if not page_hits:
            return False, 0.0

        top_page_sim = page_hits[0][1]
        top_sent_sim = sent_hits[0][1] if sent_hits else 0.0
        q_tokens = _content_tokens(question)

        # Measure coverage across top 3 retrieved pages
        combined_text = " ".join(chunk.text for chunk, _ in page_hits[:3])
        term_coverage = _token_match_score(q_tokens, combined_text)
        best_page_cov = max(_token_match_score(q_tokens, chunk.text) for chunk, _ in page_hits[:3])

        confidence = min(1.0, top_page_sim * 1.4 + top_sent_sim * 0.8 + term_coverage * 0.4)

        # Strict grounding check to appropriately decline unsupported questions
        if top_page_sim < 0.09:
            return False, confidence
        if q_tokens and term_coverage < 0.40:
            return False, confidence
        if best_page_cov < 0.25 and top_sent_sim < 0.14:
            return False, confidence
        if top_page_sim < 0.14 and top_sent_sim < 0.14:
            return False, confidence
        return True, confidence

    def answer_question(self, question: str, top_k: int = 4) -> dict[str, Any]:
        """Answer a user question grounded strictly in the loaded documents."""
        start = time.perf_counter()
        cleaned_q = (question or "").strip()

        if not cleaned_q:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return {
                "answer": "Please enter a question about your uploaded course documents.",
                "sources": [],
                "refused": True,
                "response_time_ms": round(elapsed_ms, 2),
                "confidence": 0.0,
                "mode": self.mode,
            }

        if not self.chunks:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return {
                "answer": f"{REFUSAL_PREFIX} No documents are currently loaded.",
                "sources": [],
                "refused": True,
                "response_time_ms": round(elapsed_ms, 2),
                "confidence": 0.0,
                "mode": self.mode,
            }

        page_hits = self.retrieve(cleaned_q, top_k=top_k)
        sent_hits = self._retrieve_sentences(cleaned_q, page_hits=page_hits, top_k=6)
        supported, confidence = self._is_supported(cleaned_q, page_hits, sent_hits)

        if not supported:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return {
                "answer": (
                    f"{REFUSAL_PREFIX} Your loaded course notes do not contain enough "
                    "relevant information to answer this question accurately. Please try "
                    "rephrasing or upload a document covering this topic."
                ),
                "sources": [],
                "refused": True,
                "response_time_ms": round(elapsed_ms, 2),
                "confidence": round(confidence, 3),
                "mode": self.mode,
            }

        # Filter to meaningful supporting sentences
        q_tokens = _content_tokens(cleaned_q)
        chosen_sents = [
            (s, sim)
            for s, sim in sent_hits
            if sim >= 0.08 or _token_match_score(q_tokens, s["text"]) >= 0.25
        ][:5]
        if not chosen_sents:
            chosen_sents = sent_hits[:3]

        # Collect unique cited (doc_name, page) references
        source_keys: list[tuple[str, int]] = []
        for s, _ in chosen_sents:
            key = (s["doc_name"], s["page"])
            if key not in source_keys:
                source_keys.append(key)
        sources = [f"{doc}, Page {pg}" for doc, pg in source_keys]

        # Optional Gemini synthesis path
        if self._gemini_client is not None:
            try:
                context_blocks = [
                    f"[{chunk.doc_name}, Page {chunk.page}]\n{chunk.text}"
                    for chunk, score in page_hits
                    if score >= 0.05
                ]
                prompt = (
                    "You are an AI Study & Knowledge Assistant. Answer the student's question "
                    "using ONLY the provided context passages. Cite sources inline as "
                    "[filename, Page X]. If the answer is not clearly present in the context, "
                    f"reply exactly with: {REFUSAL_PREFIX}\n\n"
                    "Context:\n"
                    + "\n\n---\n\n".join(context_blocks)
                    + f"\n\nQuestion: {cleaned_q}\nAnswer:"
                )
                resp = self._gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                text = (resp.text or "").strip()
                if text:
                    refused = REFUSAL_PREFIX.lower() in text.lower()
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    return {
                        "answer": text,
                        "sources": [] if refused else sources,
                        "refused": refused,
                        "response_time_ms": round(elapsed_ms, 2),
                        "confidence": round(confidence, 3),
                        "mode": self.mode,
                    }
            except Exception:
                # Fall back seamlessly to local grounded extraction
                pass

        # Local grounded extractive response
        bullets = [f"{s['text']} *([{s['doc_name']}, Page {s['page']}])*" for s, _ in chosen_sents]
        if len(bullets) == 1:
            body = bullets[0]
        else:
            body = "Based on the uploaded course notes:\n\n" + "\n".join(f"- {b}" for b in bullets)

        sources_md = "\n\n**Sources:** " + " | ".join(f"`[{src}]`" for src in sources)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "answer": body + sources_md,
            "sources": sources,
            "refused": False,
            "response_time_ms": round(elapsed_ms, 2),
            "confidence": round(confidence, 3),
            "mode": "Local TF-IDF RAG (Offline)",
        }

    def summarize_document(self, doc_name: str) -> str:
        """Generate a structured summary with page references for the selected document."""
        if not doc_name or doc_name not in self.documents:
            return "Please select a valid loaded document to summarize."

        rec = self.documents[doc_name]
        if self._gemini_client is not None:
            try:
                full_text = "\n\n".join(f"[Page {p.page}]\n{p.text}" for p in rec.pages)
                prompt = (
                    f"Summarize the following educational document ('{rec.name}') in clear bullet points "
                    "grouped by page or section. Include page references like (Page X).\n\n"
                    f"{full_text[:18000]}"
                )
                resp = self._gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                if resp.text and resp.text.strip():
                    return f"### Summary: `{rec.name}` ({rec.num_pages} pages)\n\n{resp.text.strip()}"
            except Exception:
                pass

        lines = [
            f"### Summary: `{rec.name}`",
            f"**Length:** {rec.num_pages} page(s) · {rec.num_chars:,} characters\n",
            "**Section-by-Section Highlights:**",
        ]
        for p in rec.pages:
            heading = p.heading or f"Section {p.page}"
            sents = _split_sentences(p.text)
            # Pick the 2 most informative sentences on each page
            key_sents = [s for s in sents if not s.startswith(heading) and len(s) >= 35][:2]
            if not key_sents:
                key_sents = sents[:2]
            lines.append(f"\n**{heading}** *(Page {p.page})*")
            for s in key_sents:
                lines.append(f"- {s}")
        return "\n".join(lines)

    def generate_practice_questions(self, doc_name: str | None = None) -> str:
        """Generate exactly 5 practice questions with an answer key and page references."""
        if not self.documents:
            return "No documents are loaded. Please upload course notes first."

        if doc_name and doc_name != "All Documents":
            if doc_name not in self.documents:
                return f"Document '{doc_name}' is not loaded."
            target_pages = self.documents[doc_name].pages
            scope_label = f"`{doc_name}`"
        else:
            target_pages = self.chunks
            scope_label = f"All Loaded Documents ({len(self.documents)})"

        if self._gemini_client is not None:
            try:
                excerpt = "\n\n".join(
                    f"[{p.doc_name}, Page {p.page}]\n{p.text}" for p in target_pages[:12]
                )
                prompt = (
                    "Generate EXACTLY 5 study practice questions based strictly on the material below. "
                    "Format as:\n"
                    "### 5 Practice Questions\n1. ...\n...\n5. ...\n\n"
                    "### Answer Key\n1. ... [filename, Page X]\n...\n5. ... [filename, Page X]\n\n"
                    f"Material:\n{excerpt[:16000]}"
                )
                resp = self._gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                if resp.text and resp.text.strip():
                    return f"**Scope:** {scope_label}\n\n{resp.text.strip()}"
            except Exception:
                pass

        # Deterministic, high-quality local question generation from factual sentences
        candidates: list[dict[str, Any]] = []
        patterns = [
            (r"^([A-Z][A-Za-z0-9\s\-()/]{2,45}?)\s+(?:is|are|refers to|means|measures|guarantees|ensures|uses|provides|enables)\s+(.+)$", "define"),
            (r"^In\s+([^,]+),\s+(.+)$", "context"),
        ]
        for p in target_pages:
            for sent in _split_sentences(p.text):
                if len(sent) < 45 or len(sent) > 260:
                    continue
                matched_q = None
                for pat, kind in patterns:
                    m = re.match(pat, sent)
                    if m:
                        subject = m.group(1).strip()
                        if kind == "define" and len(subject.split()) <= 7 and not subject.lower().startswith(("it ", "they ", "this ", "these ", "if ", "for ")):
                            matched_q = f"What is **{subject}** according to the course notes, and why is it important?"
                        elif kind == "context" and len(subject.split()) <= 5:
                            matched_q = f"According to the notes, what happens in **{subject}**?"
                        break
                if matched_q:
                    candidates.append(
                        {
                            "question": matched_q,
                            "answer": sent,
                            "source": f"{p.doc_name}, Page {p.page}",
                            "page_key": (p.doc_name, p.page),
                        }
                    )

        # Diversify across pages/documents to pick exactly 5 distinct questions
        picked: list[dict[str, Any]] = []
        used_pages: set[tuple[str, int]] = set()
        for c in candidates:
            if c["page_key"] not in used_pages:
                picked.append(c)
                used_pages.add(c["page_key"])
                if len(picked) == 5:
                    break
        if len(picked) < 5:
            seen_q = {p["question"] for p in picked}
            for c in candidates:
                if c["question"] not in seen_q:
                    picked.append(c)
                    seen_q.add(c["question"])
                    if len(picked) == 5:
                        break

        # Fallback if a tiny custom document had fewer than 5 matching definitions
        if len(picked) < 5:
            for p in target_pages:
                heading = p.heading or f"Page {p.page}"
                sents = _split_sentences(p.text)
                ans = sents[0] if sents else p.text[:220]
                picked.append(
                    {
                        "question": f"Summarize the key concept introduced in **{heading}** (`{p.doc_name}`, Page {p.page}).",
                        "answer": ans,
                        "source": f"{p.doc_name}, Page {p.page}",
                        "page_key": (p.doc_name, p.page),
                    }
                )
                if len(picked) == 5:
                    break

        q_lines = [f"### 5 Practice Questions\n**Scope:** {scope_label}\n"]
        a_lines = ["\n### Answer Key"]
        for i, item in enumerate(picked[:5], start=1):
            q_lines.append(f"{i}. {item['question']}")
            a_lines.append(f"{i}. {item['answer']} *([{item['source']}])*")
        return "\n".join(q_lines + a_lines)
