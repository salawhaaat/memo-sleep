"""Adapt real Git changes for the existing incremental chunk index."""

from pathlib import PurePosixPath

from memo_sleep.data import corpus
from memo_sleep.search import index_bench


def change_operations(entries: list[dict]) -> list[tuple[str, str]]:
    """Express a Git rename as removal plus insertion so exact text can be reused."""
    prefix = corpus.DOCS_PATH + "/"

    def relative(path):
        return (
            path.removeprefix(prefix)
            if path.startswith(prefix) and PurePosixPath(path).suffix in index_bench.DOC_SUFFIXES
            else None
        )

    operations = []
    for entry in entries:
        path = relative(entry["path"])
        status = entry["status"]
        if status == "R":
            old_path = relative(entry["old_path"])
            if old_path is not None:
                operations.append(("D", old_path))
            if path is not None:
                operations.append(("A", path))
        elif path is not None:
            if status not in ("A", "M", "D"):
                raise ValueError(f"Unsupported documentation change status: {status} {path}")
            operations.append((status, path))
    return operations


def current_and_history(ranked: list[dict]) -> list[dict]:
    """Reserve one result for each source type that can substantiate a change."""
    evidence = []
    for source_kind in ("snapshot", "signed_hunk"):
        source = next((row for row in ranked if row["kind"] == source_kind), None)
        if source is not None:
            evidence.append(source)
    return evidence
