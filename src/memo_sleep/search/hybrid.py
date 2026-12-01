"""Versioned hybrid retrieval for the dynamic MeMo comparison."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from memo_sleep.data import corpus
from memo_sleep.data.commit_index import change_operations
from memo_sleep.evaluation import evaluate
from memo_sleep.search import dense, index_bench, lexical

WINDOWS = (0, 1, 4, 7)
OUT = dense.ROOT / "data" / "results" / "dynamic-memo-v2" / "comparison-v1"
CANDIDATES = 16
RRF_K = 60
LEXICAL_WEIGHT = 0.01


class WindowCorpus(index_bench.Corpus):
    def changes(self, night: int) -> list[tuple[str, str]]:
        if night == 0:
            return []
        previous = WINDOWS[WINDOWS.index(night) - 1]
        before, after = set(self.paths(previous)), set(self.paths(night))
        prefix = corpus.DOCS_PATH + "/"
        return change_operations(
            [{"status": "D", "path": prefix + path} for path in sorted(before - after)]
            + [{"status": "A", "path": prefix + path} for path in sorted(after - before)]
            + [
                {"status": "M", "path": prefix + path}
                for path in sorted(before & after)
                if self.manifest_sha(previous, path) != self.manifest_sha(night, path)
            ]
        )


def _fused_hits(index, bm25, lookup, question, query_vector):
    fused = {}
    keyword = index_bench.bm25_search(bm25, lookup, question, k=CANDIDATES)
    dense = index_bench.dense_search(index, query_vector, k=CANDIDATES)
    for hits in (keyword, dense):
        for rank, (chunk, _) in enumerate(hits, start=1):
            key = chunk["chunk_id"]
            fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
    terms = {term for term in lexical.tokenize(question) if term in bm25.idf}
    term_weight = sum(bm25.idf[term] for term in sorted(terms)) or 1.0

    # Preserve literal identifiers on close rankings without a second model.
    def score(chunk_id):
        matches = terms.intersection(lexical.tokenize(lookup[chunk_id]["text"]))
        coverage = sum(bm25.idf[term] for term in sorted(matches)) / term_weight
        return fused[chunk_id] + LEXICAL_WEIGHT * coverage

    return sorted(((lookup[key], score(key)) for key in fused), key=lambda hit: (-hit[1], hit[0]["chunk_id"]))


class HybridRetriever:
    def __init__(self):
        self.corpus = WindowCorpus()
        self.encoder = dense.Encoder()
        self.snapshots = {}
        self.history = {}

    def _indexes(self, night):
        if night not in self.snapshots:
            root = index_bench.INDEX_DIR / "incremental" / f"night_{night:02d}"
            index = index_bench.Index.load(root)
            expected = {path: self.corpus.manifest_sha(night, path) for path in self.corpus.paths(night)}
            if (
                index.night != night
                or index.files != expected
                or any(
                    chunk["provenance"]["revision"] != self.corpus.boundary(night)["revision"]
                    or chunk["cache_key"] != self.encoder.cache_key(chunk["text"])
                    for chunk in index.chunks
                )
            ):
                raise ValueError(f"Stored snapshot index has inconsistent provenance at night {night}")
            self.snapshots[night] = (index, *index_bench.bm25(index))
        if night not in self.history:
            sources = {
                item.document.path: item
                for item in self.corpus.reader.history(night)
                if item.provenance["kind"] == "signed_hunk"
            }
            history_bm25 = lexical.BM25Index([item.document for item in sources.values()]) if sources else None
            self.history[night] = history_bm25, sources
        return self.snapshots[night], self.history[night]

    def retrieve(self, night: int, question: str, *, arm: str = "hybrid") -> list[dict]:
        if night not in WINDOWS:
            raise ValueError(f"Expected a frozen comparison window, got {night}")
        if arm not in ("hybrid", "bm25"):
            raise ValueError(f"Unknown retrieval arm {arm!r}")
        (index, bm25, lookup), (history_bm25, history_sources) = self._indexes(night)
        if arm == "hybrid":
            encoded = self.encoder.content_tokens(question)
            if len(encoded.ids) > dense.MAX_CONTENT_TOKENS:
                question = question[: encoded.offsets[dense.MAX_CONTENT_TOKENS - 1][1]]
            ranked = _fused_hits(index, bm25, lookup, question, self.encoder.embed(question))
        else:
            ranked = index_bench.bm25_search(bm25, lookup, question, k=CANDIDATES)
        history_hits = history_bm25.search(question, 1) if history_bm25 else []
        evidence = []
        for chunk, score in ranked[: 2 - len(history_hits)]:
            evidence.append(
                chunk["provenance"]
                | {
                    "source_id": chunk["chunk_id"],
                    "heading": chunk["heading"],
                    "excerpt": chunk["text"],
                    "score": score,
                }
            )
        for doc, score in history_hits:
            provenance = history_sources[doc.path].provenance
            _, excerpt = evaluate.query_excerpt(doc.text, question, signed=True)
            evidence.append(provenance | {"source_id": doc.path, "excerpt": excerpt, "score": score})
        if any(source["night"] > night for source in evidence):
            raise ValueError("Retrieval contains a future revision")
        return evidence

    def evidence(self, night: int, question: str, *, arm: str = "hybrid") -> list[str]:
        return [
            evaluate.retrieval_message("", [source]).split("\n\n", 2)[-1]
            for source in self.retrieve(night, question, arm=arm)
        ]


def benchmark_updates(output: Path) -> None:
    retriever = HybridRetriever()
    corpus, encoder = retriever.corpus, retriever.encoder
    previous = index_bench.Index.load(index_bench.INDEX_DIR / "incremental" / "night_00")
    results = []
    for night in WINDOWS[1:]:
        started = time.perf_counter()
        incremental, inc_stats = index_bench.incremental_update(corpus, encoder, previous, night)
        inc_sec = time.perf_counter() - started
        started = time.perf_counter()
        full, full_stats = index_bench.full_build(corpus, encoder, night)
        full_sec = time.perf_counter() - started
        (serving, _, _), _ = retriever._indexes(night)
        for index in (incremental, serving):
            if (
                full.chunks != index.chunks
                or full.files != index.files
                or not np.array_equal(full.vectors, index.vectors)
            ):
                raise ValueError(f"Rebuilt vector index differs at night {night}")
        question = next(item["question"] for item in corpus.questions() if item["night"] == night)
        examples = retriever.retrieve(night, question)
        if not any(item["kind"] == "snapshot" and item["night"] == night for item in examples):
            raise ValueError(f"No active snapshot evidence in verification query for night {night}")
        results.append(
            {
                "from_night": previous.night,
                "night": night,
                "incremental_seconds": inc_sec,
                "full_rebuild_seconds": full_sec,
                "chunks_embedded_incremental": inc_stats["chunks_embedded"],
                "chunks_embedded_rebuild": full_stats["chunks_embedded"],
                "exact_match_with_full_rebuild": True,
            }
        )
        previous = incremental
        print(json.dumps(results[-1]), flush=True)
    evaluate._publish(
        output,
        {
            "scope": "MiniLM snapshot index build and embed wall time, excluding write, lexical and history build",
            "encoder_sha256": encoder.identity_sha,
            "reranker": "IDF-weighted lexical match coverage, no cached cross-encoder",
            "windows": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "rag-update-timings.json")
    args = parser.parse_args()
    benchmark_updates(args.output.resolve())
