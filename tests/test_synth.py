from memo_sleep.data import synth

DIFF = """diff --git a/src/oss/langgraph/a.mdx b/src/oss/langgraph/a.mdx
index 1..2 100644
--- a/src/oss/langgraph/a.mdx
+++ b/src/oss/langgraph/a.mdx
@@ -1 +1 @@
-old
+new
diff --git a/src/oss/langgraph/sub/b.mdx b/src/oss/langgraph/sub/b.mdx
deleted file mode 100644
--- a/src/oss/langgraph/sub/b.mdx
+++ /dev/null
@@ -1 +0,0 @@
-gone
"""


def test_split_diff():
    h = synth.split_diff(DIFF)
    assert set(h) == {"a.mdx", "sub/b.mdx"}
    assert "+new" in h["a.mdx"] and "gone" not in h["a.mdx"]
    assert "-gone" in h["sub/b.mdx"] and "+new" not in h["sub/b.mdx"]


def _fact(fid, file, kind="snapshot", **kw):
    f = {
        "fact_id": fid,
        "file": file,
        "kind": kind,
        "statement": "s",
        "question": "q " + fid,
        "answer": "a",
        "train_questions": ["t1 " + fid, "t2 " + fid, "t3 " + fid],
    }
    f.update(kw)
    return f


def test_supersession(monkeypatch):
    reg = []
    synth.apply_night_to_registry(
        reg,
        [_fact("s_a", "a.mdx"), _fact("s_c", "c.mdx"), _fact("s_b", "sub/b.mdx"), _fact("s_a2", "a.mdx")],
        0,
        {"changed_files": []},
    )
    meta = {
        "changed_files": [
            {"path": "src/oss/langgraph/a.mdx", "status": "M"},
            {"path": "src/oss/langgraph/sub/b.mdx", "status": "D"},
        ],
        "diff": DIFF,
    }
    monkeypatch.setattr(
        synth, "_call_all", lambda calls: [{"pairs": [["s_a", "n1_a"], ["s_c", "n1_a"]], "invalidated": []}]
    )
    new = [_fact("n1_a", "a.mdx", "changed", answer_before="x")]
    synth.apply_night_to_registry(reg, new, 1, meta)
    by = {f["fact_id"]: f for f in reg}
    assert by["s_a"]["valid_to"] == 1 and by["n1_a"]["supersedes"] == "s_a"
    assert by["n1_a"]["valid_from"] == 1 and by["n1_a"]["valid_to"] is None
    assert by["s_b"]["valid_to"] == 1  # deleted file
    assert by["s_c"]["valid_to"] is None  # id not in touched files is ignored
    assert by["s_a2"]["valid_to"] is None


def test_train_records_exclude_eval_question():
    f = _fact(
        "n1_a",
        "a.mdx",
        "renamed",
        answer="use New",
        answer_before="old",
        date="2026-01-02",
        question_old_name="How to use Old?",
        train_questions_old_name=["Old usage?", "How to use Old?"],
    )
    f["train_questions"].append(f["question"])
    recs = synth.train_records([f, _fact("s_a", "a.mdx")])
    qs = [r["messages"][0]["content"] for r in recs]
    assert f["question"] not in qs and "How to use Old?" not in qs
    assert "Old usage?" in qs
    r = recs[0]
    assert r["messages"][1]["content"] == "use New (source: a.mdx, updated 2026-01-02)"
    assert recs[-1]["messages"][1]["content"] == "a (source: a.mdx)"
    assert r["fact_id"] == "n1_a" and [m["role"] for m in r["messages"]] == ["user", "assistant"]


def test_clean_questions_dedupes():
    assert synth._clean_questions("Q?", ["q?", "A", "a", "B", "C", "D"]) == ["A", "B", "C"]


def test_extract_change_facts_mocked(monkeypatch, tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "a.mdx").write_text("ZZNEWBODY")
    meta = {
        "night": 1,
        "end_date": "2026-02-03T10:00:00Z",
        "diff": DIFF,
        "snapshot_dir": str(snap),
        "changed_files": [
            {"path": "src/oss/langgraph/a.mdx", "status": "M"},
            {"path": "src/oss/langgraph/sub/b.mdx", "status": "D"},
        ],
    }
    monkeypatch.setattr(synth, "load_night", lambda k: meta)
    prompts = []

    def fake(calls):
        prompts.extend(c["prompt"] for c in calls)
        return [
            {
                "facts": [
                    {
                        "kind": "changed",
                        "statement": "s",
                        "question": "q",
                        "answer": "new",
                        "answer_before": "old",
                        "train_questions": ["q", "p1", "p2", "p3"],
                    }
                ]
            },
            {"facts": []},
        ]

    monkeypatch.setattr(synth, "_call_all", fake)
    facts = synth.extract_change_facts(1)
    assert len(facts) == 1 and facts[0]["date"] == "2026-02-03" and facts[0]["night"] == 1
    assert facts[0]["train_questions"] == ["p1", "p2", "p3"]
    assert "ZZNEWBODY" in prompts[0] and "ZZNEWBODY" not in prompts[1] and "-gone" in prompts[1]
