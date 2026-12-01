import json

import pytest

from memo_sleep.search import lexical


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "nights"
    path = root / "night_01" / "snapshot"
    path.mkdir(parents=True)
    (path / "api.mdx").write_text("# API\n\nThe normalizedFinishReason field replaces reason.", encoding="utf-8")
    (path / "deploy.mdx").write_text("# Deployment\n\nDeploy the application with the command line.", encoding="utf-8")
    meta = {
        "commits": [
            {"date": "2026-07-04T12:00:00Z", "subject": "Rename reason to normalizedFinishReason"},
            {"date": "2026-07-05T12:00:00Z", "subject": "Clarify deploy command"},
        ]
    }
    (root / "night_01" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def test_retrievers_find_relevant_docs(snapshot):
    query = "What replaced the reason field?"
    bm25 = lexical.retrieve(1, query, "bm25", root=snapshot)
    lsa = lexical.retrieve(1, query, "lsa", root=snapshot)
    changelog = lexical.retrieve(1, query, "changelog", root=snapshot)
    assert bm25[0].path == "api.mdx"
    assert lsa[0].path == "api.mdx"
    assert any("normalizedFinishReason" in doc.text for doc in changelog)


def test_empty_query_returns_no_hits():
    index = lexical.BM25Index([lexical.Document("a.mdx", "reason field")])
    assert index.search("unmatched") == []
