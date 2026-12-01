"""CPU-only retrieval baselines over each night’s documentation snapshot."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NIGHTS_DIR = Path("data/nights")
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


@dataclass(frozen=True)
class Document:
    path: str
    text: str


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def load_documents(night: int, root: Path = NIGHTS_DIR) -> list[Document]:
    snapshot = root / f"night_{night:02d}" / "snapshot"
    if not snapshot.is_dir():
        raise FileNotFoundError(f"snapshot not found: {snapshot}")
    return [
        Document(path.relative_to(snapshot).as_posix(), path.read_text(encoding="utf-8"))
        for path in sorted(snapshot.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".md", ".mdx"}
    ]


def load_changelog(night: int, root: Path = NIGHTS_DIR) -> list[Document]:
    meta_path = root / f"night_{night:02d}" / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"night metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    entries = [f"{commit['date'][:10]}: {commit['subject']}" for commit in meta.get("commits", [])]
    return [Document("CHANGELOG.md", "\n".join(entries))] if entries else []


class BM25Index:
    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("cannot index an empty document collection")
        self.documents = documents
        self.k1, self.b = k1, b
        self.tokens = [tokenize(doc.text) for doc in documents]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.lengths) / len(self.lengths) or 1.0
        self.term_freqs = [Counter(tokens) for tokens in self.tokens]
        df = Counter(term for terms in (set(t) for t in self.tokens) for term in terms)
        n = len(documents)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        qterms = tokenize(query)
        scored = []
        for i, doc in enumerate(self.documents):
            score = 0.0
            length_norm = 1 - self.b + self.b * self.lengths[i] / self.avg_length
            for term in qterms:
                tf = self.term_freqs[i][term]
                if tf:
                    score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
            scored.append((doc, score))
        scored.sort(key=lambda hit: (-hit[1], hit[0].path))
        return [hit for hit in scored[:k] if hit[1] > 0]


class LSAIndex:
    """Latent-semantic document vectors derived from TF-IDF with a small SVD."""

    def __init__(self, documents: list[Document], dimensions: int = 64):
        if not documents:
            raise ValueError("cannot index an empty document collection")
        self.documents = documents
        tokenized = [Counter(tokenize(doc.text)) for doc in documents]
        vocabulary = sorted({term for counts in tokenized for term in counts})
        if not vocabulary:
            raise ValueError("documents contain no indexable tokens")
        self.term_index = {term: i for i, term in enumerate(vocabulary)}
        n_docs = len(documents)
        df = Counter(term for counts in tokenized for term in counts)
        self.idf = {term: math.log((1 + n_docs) / (1 + df[term])) + 1 for term in vocabulary}
        matrix = np.zeros((n_docs, len(vocabulary)), dtype=np.float32)
        for row, counts in enumerate(tokenized):
            for term, tf in counts.items():
                col = self.term_index[term]
                matrix[row, col] = (1 + math.log(tf)) * self.idf[term]
        _, singular_values, right_vectors = np.linalg.svd(matrix, full_matrices=False)
        rank = min(dimensions, len(singular_values))
        self.right_vectors = right_vectors[:rank]
        self.doc_vectors = matrix @ self.right_vectors.T

    def _query_vector(self, query: str) -> np.ndarray:
        counts = Counter(token for token in tokenize(query) if token in self.term_index)
        vector = np.zeros(len(self.term_index), dtype=np.float32)
        for term, tf in counts.items():
            vector[self.term_index[term]] = (1 + math.log(tf)) * self.idf[term]
        return vector @ self.right_vectors.T

    def search(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        query_vector = self._query_vector(query)
        qnorm = np.linalg.norm(query_vector)
        if qnorm == 0:
            return []
        norms = np.linalg.norm(self.doc_vectors, axis=1)
        scores = self.doc_vectors @ query_vector / np.maximum(norms * qnorm, 1e-12)
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.documents[i].path))
        return [(self.documents[i], float(scores[i])) for i in order[:k] if scores[i] > 0]


class NightRetriever:
    def __init__(self, night: int, root: Path = NIGHTS_DIR):
        documents = load_documents(night, root)
        self.bm25 = BM25Index(documents)
        self.lsa = LSAIndex(documents)
        changelog = load_changelog(night, root)
        self.changelog = BM25Index(changelog) if changelog else None

    def retrieve(self, question: str, system: str, top_k: int = 4) -> list[Document]:
        if system == "bm25":
            hits = self.bm25.search(question, top_k)
        elif system == "lsa":
            hits = self.lsa.search(question, top_k)
        elif system == "changelog":
            # T3 combines nightly commit summaries with BM25 over the current docs.
            changelog = self.changelog.search(question, 2) if self.changelog else []
            grep = self.bm25.search(question, max(top_k - len(changelog), 1))
            hits = changelog + grep
        else:
            raise ValueError(f"unknown retrieval system: {system}")
        return [doc for doc, _ in hits]


def retrieve(night: int, question: str, system: str, *, top_k: int = 4, root: Path = NIGHTS_DIR) -> list[Document]:
    return NightRetriever(night, root).retrieve(question, system, top_k)


def format_context(documents: list[Document], date: str, max_chars: int = 2400) -> str:
    blocks = []
    for doc in documents:
        text = re.sub(r"\n{3,}", "\n\n", doc.text).strip()
        blocks.append(f"[{doc.path}, {date}]\n{text[:max_chars]}")
    return "\n\n---\n\n".join(blocks)
