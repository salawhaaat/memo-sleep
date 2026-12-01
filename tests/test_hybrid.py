import pytest

from memo_sleep.search.hybrid import HybridRetriever
from memo_sleep.search.lexical import BM25Index, Document


def test_history_cannot_displace_fused_snapshot(monkeypatch):
    from memo_sleep.search import hybrid

    class Encoder:
        def content_tokens(self, question):
            return type("Encoding", (), {"ids": [1]})()

        def embed(self, question):
            return [1.0]

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.encoder = Encoder()
    snapshot = {
        "chunk_id": "snap-key",
        "heading": "Tools",
        "text": "Enable unique_tool for tracing.",
        "provenance": {"kind": "snapshot", "night": 4, "path": "guide.mdx", "revision": "snapshot-rev"},
    }
    diff = Document("diff-key", "- Use old_tool\n+ Use unique_tool")
    source = hybrid.evaluate.Source(
        diff,
        {
            "kind": "signed_hunk",
            "night": 1,
            "path": "guide.mdx",
            "revision": "history-rev",
        },
    )
    history = (BM25Index([diff]), {diff.path: source})
    monkeypatch.setattr(retriever, "_indexes", lambda night: ((None, None, None), history))
    monkeypatch.setattr(hybrid, "_fused_hits", lambda *args: [(snapshot, 0.5)])

    evidence = retriever.retrieve(4, "When did unique_tool replace old_tool?")
    assert [row["kind"] for row in evidence] == ["snapshot", "signed_hunk"]
    assert [row["revision"] for row in evidence] == ["snapshot-rev", "history-rev"]
    assert "+ Use unique_tool" in evidence[1]["excerpt"]
    with pytest.raises(ValueError, match="future revision"):
        retriever.retrieve(0, "unique_tool")
