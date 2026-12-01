"""Index update benchmark and retrieval receipts for vector-rag-v1.

Phases (resumable; each writes under data/results/vector-rag-v1):
  identity   verify encoder files and write model-identity.json
  index      initial build, full rebuild and warm incremental update for nights 1..7, verification
  cold       fresh-process cold starts (load encoder + saved index, query, cold incremental update)
  retrieve   top-4 receipts for the frozen questions at nights 1, 4, 7 (both chunk arms)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from memo_sleep.data import corpus
from memo_sleep.evaluation import evaluate
from memo_sleep.experiments import night_zero
from memo_sleep.search import dense, lexical

BUNDLE = dense.ROOT / "data" / "runs" / "clean-fixed-v1"
NIGHTS = dense.ROOT / "data" / "nights"
INDEX_DIR = dense.OUT / "indexes"
BENCH_DIR = dense.OUT / "bench"
RETRIEVAL_DIR = dense.OUT / "retrieval"
EMBED_TOL = 1e-6
DOC_SUFFIXES = (".md", ".mdx")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=True))
    os.replace(tmp, path)


class Corpus:
    def __init__(self):
        self.bundle = night_zero.load_bundle(BUNDLE)
        self.reader = evaluate.RetrievalCorpus(self.bundle, NIGHTS)

    def boundary(self, night: int) -> dict:
        return self.reader._meta(night)[1]

    def paths(self, night: int) -> list[str]:
        prefix = f"data/nights/night_{night:02d}/snapshot/"
        return sorted(
            key.removeprefix(prefix)
            for key in self.reader.inventories
            if key.startswith(prefix) and key.endswith(DOC_SUFFIXES)
        )

    def read(self, night: int, path: str) -> tuple[str, str]:
        raw, record = self.reader._input(night, f"snapshot/{path}")
        return raw.decode("utf-8"), record["input_sha256"]

    def manifest_sha(self, night: int, path: str) -> str:
        return self.reader.inventories[f"data/nights/night_{night:02d}/snapshot/{path}"]

    def changes(self, night: int) -> list[tuple[str, str]]:
        meta = self.reader._meta(night)[0]
        prefix = f"{corpus.DOCS_PATH}/"
        out = []
        for entry in meta["changed_files"]:
            path = entry["path"]
            if path.startswith(prefix) and path.endswith(DOC_SUFFIXES):
                out.append((entry["status"], path.removeprefix(prefix)))
        return out

    def questions(self) -> list[dict]:
        cases, _ = evaluate._frozen_cases(self.bundle)
        seen = {}
        for case in cases:
            seen.setdefault((case.item["night"], case.item["qid"]), case.item)
        return [seen[key] for key in sorted(seen)]


def provenance(boundary: dict, night: int, path: str, file_sha: str) -> dict:
    return dict(
        boundary,
        input=f"data/nights/night_{night:02d}/snapshot/{path}",
        input_sha256=file_sha,
        kind="snapshot",
        path=path,
    )


class Index:
    """Chunks ordered by (path, file order) with aligned float32 vectors."""

    def __init__(self, night, files, chunks, vectors):
        self.night, self.files, self.chunks, self.vectors = night, files, chunks, vectors

    def by_key(self) -> dict:
        return {chunk["cache_key"]: self.vectors[i] for i, chunk in enumerate(self.chunks)}

    def save(self, directory: Path) -> int:
        import numpy as np

        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as stream:
            for chunk in self.chunks:
                stream.write(json.dumps(chunk, ensure_ascii=False, sort_keys=True) + "\n")
        np.save(directory / "vectors.npy", self.vectors)
        write_json(directory / "files.json", {"night": self.night, "files": self.files})
        return sum((directory / name).stat().st_size for name in ("chunks.jsonl", "vectors.npy", "files.json"))

    @classmethod
    def load(cls, directory: Path) -> Index:
        import numpy as np

        chunks = [json.loads(line) for line in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        meta = json.loads((directory / "files.json").read_text())
        return cls(meta["night"], meta["files"], chunks, np.load(directory / "vectors.npy"))


def _chunk_records(path, text, encoder):
    return [
        {
            "chunk_id": c.chunk_id,
            "path": c.path,
            "heading": c.heading,
            "ordinal": c.ordinal,
            "text": c.text,
            "cache_key": encoder.cache_key(c.text),
        }
        for c in dense.chunk_file(path, text, encoder)
    ]


def _assemble(night, boundary, per_file, files, cache, encoder, times, stats):
    import numpy as np

    started = time.perf_counter()
    chunks, vectors, to_embed = [], [], []
    for path in sorted(per_file):
        for record in per_file[path]:
            chunk = dict(record, provenance=provenance(boundary, night, path, files[path]))
            chunks.append(chunk)
            vectors.append(cache.get(chunk["cache_key"]))
            if vectors[-1] is None:
                to_embed.append(len(chunks) - 1)
    times["assemble"] = time.perf_counter() - started
    started = time.perf_counter()
    tokens_before = encoder.tokens_embedded
    fresh = {}
    for i in to_embed:
        key = chunks[i]["cache_key"]
        if key not in fresh:
            fresh[key] = encoder.embed(chunks[i]["text"])
        vectors[i] = fresh[key]
    times["embed"] = time.perf_counter() - started
    stats.update(
        chunks_total=len(chunks),
        chunks_reused=len(chunks) - len(to_embed),
        chunks_embedded=len(fresh),
        encoder_calls=len(fresh),
        tokens_embedded=encoder.tokens_embedded - tokens_before,
    )
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 384), np.float32)
    return Index(night, files, chunks, matrix)


def full_build(corpus: Corpus, encoder, night: int) -> tuple[Index, dict]:
    times, stats = {}, {"mode": "full", "night": night}
    started = time.perf_counter()
    boundary = corpus.boundary(night)
    paths = corpus.paths(night)
    texts, files = {}, {}
    for path in paths:
        texts[path], files[path] = corpus.read(night, path)
    times["scan"] = time.perf_counter() - started
    started = time.perf_counter()
    per_file = {path: _chunk_records(path, texts[path], encoder) for path in paths}
    times["chunk"] = time.perf_counter() - started
    stats.update(
        files_scanned=len(paths), files_rechunked=len(paths), chars_rechunked=sum(len(t) for t in texts.values())
    )
    index = _assemble(night, boundary, per_file, files, {}, encoder, times, stats)
    return index, {"times": times, **stats}


def incremental_update(corpus: Corpus, encoder, previous: Index, night: int) -> tuple[Index, dict]:
    times, stats = {}, {"mode": "incremental", "night": night, "from_night": previous.night}
    started = time.perf_counter()
    boundary = corpus.boundary(night)
    changes = corpus.changes(night)
    statuses = {status for status, _ in changes}
    if not statuses <= {"A", "M", "D"}:
        raise ValueError(f"Unsupported change statuses at night {night}: {statuses}")
    added = sorted(p for s, p in changes if s == "A")
    modified = sorted(p for s, p in changes if s == "M")
    deleted = sorted(p for s, p in changes if s == "D")
    times["plan"] = time.perf_counter() - started
    started = time.perf_counter()
    texts, files = {}, dict(previous.files)
    for path in deleted:
        files.pop(path)
    for path in added + modified:
        texts[path], files[path] = corpus.read(night, path)
    times["scan"] = time.perf_counter() - started
    deleted_by_sha = {}
    for path in deleted:
        deleted_by_sha.setdefault(previous.files[path], []).append(path)
    renames = {}
    for path in added:
        sources = deleted_by_sha.get(files[path])
        if sources:
            renames[path] = sources.pop(0)
    started = time.perf_counter()
    old_by_file = {}
    for chunk in previous.chunks:
        old_by_file.setdefault(chunk["path"], []).append(chunk)
    per_file = {}
    rechunked = []
    for path in files:
        if path in renames:
            per_file[path] = [
                {
                    **{k: v for k, v in c.items() if k != "provenance"},
                    "path": path,
                    "chunk_id": f"{path}::{c['heading']}::{c['ordinal']}",
                }
                for c in old_by_file[renames[path]]
            ]
        elif path in texts:
            per_file[path] = _chunk_records(path, texts[path], encoder)
            rechunked.append(path)
        else:
            per_file[path] = [{k: v for k, v in c.items() if k != "provenance"} for c in old_by_file[path]]
    times["chunk"] = time.perf_counter() - started
    unchanged = len(files) - len(added) - len(modified)
    stats.update(
        files_changed_listed=len(changes),
        files_scanned=len(texts),
        files_unchanged=unchanged,
        files_modified=len(modified),
        files_added=len(added) - len(renames),
        files_deleted=len(deleted) - len(renames),
        files_renamed=len(renames),
        renames=[[renames[p], p] for p in sorted(renames)],
        files_rechunked=len(rechunked),
        chars_rechunked=sum(len(texts[p]) for p in rechunked),
    )
    index = _assemble(night, boundary, per_file, files, previous.by_key(), encoder, times, stats)
    old_ids = {c["chunk_id"] for c in previous.chunks}
    new_ids = {c["chunk_id"] for c in index.chunks}
    stats.update(
        chunk_ids_removed=len(old_ids - new_ids),
        chunk_ids_added=len(new_ids - old_ids),
        chunk_ids_kept=len(old_ids & new_ids),
    )
    return index, {"times": times, **stats}


def dense_search(index: Index, query_vector, k=dense.TOP_K):
    scores = index.vectors @ query_vector
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), index.chunks[i]["chunk_id"]))[:k]
    return [(index.chunks[i], float(scores[i])) for i in order]


def bm25(index: Index):
    documents = [lexical.Document(c["chunk_id"], c["text"]) for c in index.chunks]
    lookup = {c["chunk_id"]: c for c in index.chunks}
    return lexical.BM25Index(documents), lookup


def bm25_search(bm, lookup, question, k=dense.TOP_K):
    return [(lookup[doc.path], float(score)) for doc, score in bm.search(question, k)]


def verify(corpus, full: Index, inc: Index, query_vectors, questions) -> dict:
    import numpy as np

    mismatches = []
    ids_equal = [c["chunk_id"] for c in full.chunks] == [c["chunk_id"] for c in inc.chunks]
    texts_equal = ids_equal and all(a["text"] == b["text"] for a, b in zip(full.chunks, inc.chunks))
    prov_equal = ids_equal and all(a["provenance"] == b["provenance"] for a, b in zip(full.chunks, inc.chunks))
    files_ok = sorted(inc.files) == corpus.paths(inc.night) and all(
        inc.files[p] == corpus.manifest_sha(inc.night, p) for p in inc.files
    )
    max_diff = float(np.abs(full.vectors - inc.vectors).max()) if ids_equal and len(full.chunks) else None
    full_bm, full_lookup = bm25(full)
    inc_bm, inc_lookup = bm25(inc)
    dense_same = bm25_same = 0
    for item, vector in zip(questions, query_vectors):
        a = [c["chunk_id"] for c, _ in dense_search(full, vector)]
        b = [c["chunk_id"] for c, _ in dense_search(inc, vector)]
        dense_same += a == b
        if a != b:
            mismatches.append(
                {"arm": "dense", "qid": item["qid"], "night_of_question": item["night"], "full": a, "incremental": b}
            )
        a = [c["chunk_id"] for c, _ in bm25_search(full_bm, full_lookup, item["question"])]
        b = [c["chunk_id"] for c, _ in bm25_search(inc_bm, inc_lookup, item["question"])]
        bm25_same += a == b
        if a != b:
            mismatches.append({"arm": "bm25", "qid": item["qid"], "full": a, "incremental": b})
    return {
        "night": full.night,
        "chunk_ids_identical": ids_equal,
        "texts_identical": texts_equal,
        "provenance_identical": prov_equal,
        "file_set_and_hashes_match_manifest": files_ok,
        "embedding_max_abs_diff": max_diff,
        "embedding_tolerance": EMBED_TOL,
        "embeddings_within_tolerance": max_diff is not None and max_diff <= EMBED_TOL,
        "queries": len(questions),
        "dense_top4_identical": dense_same,
        "bm25_top4_identical": bm25_same,
        "mismatches": mismatches,
    }


def phase_identity() -> None:
    identity = dense.encoder_identity()
    write_json(dense.OUT / "model-identity.json", {"identity": identity, "sha256": dense.sha(identity)})
    print("encoder identity", dense.sha(identity))


def phase_index() -> None:
    summary_path = BENCH_DIR / "index-benchmark.json"
    if summary_path.exists():
        print(f"exists: {summary_path}")
        return
    process_start = time.perf_counter()
    corpus = Corpus()
    corpus_seconds = time.perf_counter() - process_start
    encoder = dense.Encoder()
    questions = corpus.questions()
    started = time.perf_counter()
    query_vectors = [encoder.embed(item["question"]) for item in questions]
    query_seconds = time.perf_counter() - started
    runs, checks = [], []
    initial, stats = full_build(corpus, encoder, 0)
    started = time.perf_counter()
    stats["index_bytes"] = initial.save(INDEX_DIR / "full" / "night_00")
    stats["times"]["write"] = time.perf_counter() - started
    stats["phase"] = "initial_build"
    runs.append(stats)
    print("initial", stats["chunks_total"], stats["times"], flush=True)
    previous = initial
    inc_dir = INDEX_DIR / "incremental"
    initial.save(inc_dir / "night_00")
    for night in range(1, 8):
        inc, inc_stats = incremental_update(corpus, encoder, previous, night)
        started = time.perf_counter()
        inc_stats["index_bytes"] = inc.save(inc_dir / f"night_{night:02d}")
        inc_stats["times"]["write"] = time.perf_counter() - started
        inc_stats["phase"] = "warm_incremental"
        full, full_stats = full_build(corpus, encoder, night)
        started = time.perf_counter()
        full_stats["index_bytes"] = full.save(INDEX_DIR / "full" / f"night_{night:02d}")
        full_stats["times"]["write"] = time.perf_counter() - started
        full_stats["phase"] = "warm_full_rebuild"
        started = time.perf_counter()
        bm25(full)
        full_stats["bm25_chunk_build_seconds"] = time.perf_counter() - started
        runs += [inc_stats, full_stats]
        check = verify(corpus, full, inc, query_vectors, questions)
        checks.append(check)
        print(
            night,
            "inc",
            inc_stats["chunks_embedded"],
            round(sum(inc_stats["times"].values()), 2),
            "full",
            full_stats["chunks_embedded"],
            round(sum(full_stats["times"].values()), 2),
            "verify",
            check["chunk_ids_identical"],
            check["provenance_identical"],
            check["embedding_max_abs_diff"],
            check["dense_top4_identical"],
            check["bm25_top4_identical"],
            flush=True,
        )
        previous = inc
    write_json(
        summary_path,
        {
            "encoder": encoder.identity,
            "encoder_sha256": encoder.identity_sha,
            "encoder_load_seconds_in_benchmark_process": encoder.load_seconds,
            "bundle_load_seconds": corpus_seconds,
            "query_embedding_seconds_all": query_seconds,
            "query_count": len(questions),
            "runs": runs,
            "verification": checks,
            "machine": {"python": sys.version.split()[0], "cpu_threads": dense.THREADS},
        },
    )


def phase_cold_worker(night: int) -> None:
    """Runs inside a fresh process. Prints one JSON line."""
    t0 = time.perf_counter()
    encoder = dense.Encoder()
    t1 = time.perf_counter()
    index = Index.load(INDEX_DIR / "full" / f"night_{night:02d}")
    t2 = time.perf_counter()
    corpus = Corpus()
    question = corpus.questions()[0]["question"]
    t3 = time.perf_counter()
    vector = encoder.embed(question)
    t4 = time.perf_counter()
    dense_search(index, vector)
    t5 = time.perf_counter()
    result = {
        "night": night,
        "encoder_load": t1 - t0,
        "index_load": t2 - t1,
        "bundle_load": t3 - t2,
        "first_query_embed": t4 - t3,
        "first_search": t5 - t4,
    }
    if night > 0:
        previous = Index.load(INDEX_DIR / "full" / f"night_{night - 1:02d}")
        t6 = time.perf_counter()
        _, stats = incremental_update(corpus, encoder, previous, night)
        result.update(
            prev_index_load=t6 - t5, cold_incremental=stats, cold_incremental_seconds=time.perf_counter() - t6
        )
    print("COLD " + json.dumps(result))


def phase_cold() -> None:
    path = BENCH_DIR / "cold-starts.json"
    if path.exists():
        print(f"exists: {path}")
        return
    results = []
    env = dict(os.environ, PYTHONPATH=str(dense.ROOT / "src"))
    for night in range(8):
        started = time.perf_counter()
        out = subprocess.run(
            [sys.executable, "-m", "memo_sleep.search.index_bench", "cold-worker", "--night", str(night)],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            cwd=dense.ROOT,
        )
        wall = time.perf_counter() - started
        line = next(ln for ln in out.stdout.splitlines() if ln.startswith("COLD "))
        result = json.loads(line[5:]) | {"process_wall_seconds": wall}
        results.append(result)
        print(night, round(wall, 2), round(result["encoder_load"], 3), round(result["index_load"], 3), flush=True)
    write_json(
        path,
        {"note": "Fresh python process per night; downloads excluded; OS page cache not flushed.", "results": results},
    )


def phase_retrieve() -> None:
    encoder = dense.Encoder()
    corpus = Corpus()
    questions = corpus.questions()
    for night in (1, 4, 7):
        path = RETRIEVAL_DIR / f"night_{night:02d}.json"
        if path.exists():
            print(f"exists: {path}")
            continue
        index = Index.load(INDEX_DIR / "full" / f"night_{night:02d}")
        started = time.perf_counter()
        bm, lookup = bm25(index)
        bm25_build = time.perf_counter() - started
        receipts = []
        for item in (q for q in questions if q["night"] == night):
            started = time.perf_counter()
            vector = encoder.embed(item["question"])
            embed_seconds = time.perf_counter() - started
            started = time.perf_counter()
            dense_hits = dense_search(index, vector)
            dense_seconds = time.perf_counter() - started
            started = time.perf_counter()
            lexical = bm25_search(bm, lookup, item["question"])
            bm25_seconds = time.perf_counter() - started
            for arm, hits, embed_s, search_s in (
                ("chunk_minilm", dense_hits, embed_seconds, dense_seconds),
                ("chunk_bm25", lexical, 0.0, bm25_seconds),
            ):
                receipts.append(
                    {
                        "arm": arm,
                        "night": night,
                        "qid": item["qid"],
                        "query_embed_seconds": embed_s,
                        "search_seconds": search_s,
                        "hits": [{"rank": r + 1, "score": score, **chunk} for r, (chunk, score) in enumerate(hits)],
                        "distinct_files": len({chunk["path"] for chunk, _ in hits}),
                    }
                )
        write_json(
            path,
            {
                "night": night,
                "index": f"indexes/full/night_{night:02d}",
                "encoder_sha256": encoder.identity_sha,
                "chunks": len(index.chunks),
                "bm25_chunk_build_seconds": bm25_build,
                "receipts": receipts,
            },
        )
        print(f"night {night}: {len(receipts)} receipts", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("identity", "index", "cold", "cold-worker", "retrieve"))
    parser.add_argument("--night", type=int)
    args = parser.parse_args(argv)
    if args.phase == "cold-worker":
        phase_cold_worker(args.night)
    else:
        globals()[f"phase_{args.phase}"]()


if __name__ == "__main__":
    main()
