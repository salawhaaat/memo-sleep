import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from memo_sleep.data import corpus as clean


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fact(fact_id, path, night, *, until=None, kind="snapshot", **kwargs):
    return {
        "fact_id": fact_id,
        "file": path,
        "kind": kind,
        "answer": f"Current {fact_id}",
        "valid_from": night,
        "valid_to": until,
        **kwargs,
    }


def train_row(f, boundary_date=None):
    suffix = f" (source: {f['file']}"
    if f["kind"] != "snapshot":
        suffix += f", updated {f.get('date', boundary_date)}"
    return {
        "fact_id": f["fact_id"],
        "messages": [
            {"role": "user", "content": f"Paraphrase  for {f['fact_id']}?"},
            {"role": "assistant", "content": f["answer"] + suffix + ")"},
        ],
    }


def eval_row(f, kind="stable"):
    return {
        "qid": f"{kind}-{f['fact_id']}",
        "type": kind,
        "question": f"How would you describe {f['fact_id']}?",
        "reference": f["answer"],
        "old_reference": f.get("answer_before"),
        "file": f["file"],
        "fact_id": f["fact_id"],
    }


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(
        clean,
        "NIGHT_SCHEDULE",
        (
            (3, 3, 0, 1, 1, 1),
            (1, 3, 1, 1, 1, 1),
            (1, 3, 1, 1, 1, 1),
            (0, 3, 0, 1, 0, 0),
        ),
    )
    monkeypatch.setattr(clean, "EVAL_COUNTS", {0: 1, 1: 2, 2: 2})
    monkeypatch.setattr(
        clean,
        "PANEL_CHECKS",
        (
            clean.PanelCheck(
                "updated",
                1,
                "updated.mdx",
                5,
                6,
                '"old"',
                '"new"',
                "model_id",
                "example_model",
                "Example model changes.",
            ),
        ),
    )
    monkeypatch.setattr(
        clean,
        "DELETION_CITATION_ANCHORS",
        {
            "removed": clean.DeletionAnchor(2, "gone.mdx", 7, "-## Removed landmark"),
        },
    )
    stable = fact("stable", "guides/stable.mdx", 0)
    expired = fact("expired", "expired.mdx", 0, until=1)
    gone = fact("gone", "gone.mdx", 0, until=2)
    updated = fact("updated", "updated.mdx", 1, kind="changed", date="2026-07-02", answer_before="Earlier updated")
    removed = fact("removed", "gone.mdx", 2, kind="removed", answer_before="Earlier removed")
    root = tmp_path / "source"
    write_jsonl(root / "data/facts/registry.jsonl", [stable, expired, gone, updated, removed])
    docs = clean.DOCS_PATH
    added_diff = (
        f"diff --git a/{docs}/updated.mdx b/{docs}/updated.mdx\n"
        f"--- a/{docs}/updated.mdx\n+++ b/{docs}/updated.mdx\n"
        '@@ -1 +1 @@ model\n-model = "old"\n+model = "new"\n'
    )
    deleted_diff = (
        f"diff --git a/{docs}/gone.mdx b/{docs}/gone.mdx\n"
        f"deleted file mode 100644\n--- a/{docs}/gone.mdx\n+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n-removed page\n-## Removed landmark\n"
    )
    dates = ("2026-06-30", "2026-07-03", "2026-07-08", "2026-07-12")
    snapshots = (
        [stable, expired, gone],
        [stable, expired, gone, updated],
        [expired, updated],
        [stable, expired, updated],
    )
    for night, (day, snapshot, diff) in enumerate(zip(dates, snapshots, ("", added_diff, deleted_diff, ""))):
        folder = root / "data/nights" / f"night_{night:02d}"
        for f in snapshot:
            path = folder / "snapshot" / f["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture document\n", encoding="utf-8")
        (folder / "meta.json").write_text(
            json.dumps(
                {
                    "night": night,
                    "end_date": day + "T00:00:00Z",
                    "end_rev": f"rev-{night}",
                }
            ),
            encoding="utf-8",
        )
        (folder / "diff.patch").write_text(diff, encoding="utf-8")
    training = (
        [train_row(stable), train_row(expired), train_row(gone)],
        [train_row(updated)],
        [train_row(removed, dates[2])],
        [],
    )
    evaluations = (
        [eval_row(stable)],
        [eval_row(stable), eval_row(updated, "new")],
        [eval_row(stable), eval_row(removed, "new")],
    )
    for subdir, batches in (("train", training), ("eval_expanded", evaluations)):
        for night, rows in enumerate(batches):
            write_jsonl(root / "data" / subdir / f"night_{night:02d}.jsonl", rows)
    return root, tmp_path / "bundle"


def test_prepare_preserves_rows_dates_references_and_hashes(corpus):
    root, bundle = corpus
    manifest = clean.prepare(root, bundle)
    assert manifest["counts"] == {
        "train": {"0": 3, "1": 1, "2": 1, "3": 0},
        "eval": {"0": 1, "1": 2, "2": 2},
        "train_total": 5,
        "eval_total": 5,
        "temporal_panel": 1,
    }
    assert manifest["reader_system"] == clean.READER_SYSTEM
    assert manifest["source_observation_dates"]["0"] == "2026-06-29"
    assert manifest["model"] == {"id": clean.MODEL_ID, "revision": clean.MODEL_REVISION}
    assert manifest["code_sha256"] == clean.sha256(Path(clean.__file__).read_bytes())
    for relative, digest in manifest["input_hashes"].items():
        assert digest == clean.sha256((root / relative).read_bytes())
    for relative, digest in manifest["output_hashes"].items():
        assert digest == clean.sha256((bundle / relative).read_bytes())
    assert "manifest.json" not in manifest["output_hashes"]
    assert (bundle / "registry.jsonl").read_bytes() == (root / "data/facts/registry.jsonl").read_bytes()
    assert "data/nights/night_00/snapshot/guides/stable.mdx" in manifest["input_hashes"]
    assert "data/nights/night_02/diff.patch" in manifest["input_hashes"]

    for night, target in enumerate(
        (
            "Current stable [source: guides/stable.mdx, 2026-06-29]",
            "Current updated [source: updated.mdx, 2026-07-02]",
            "Current removed [source: gone.mdx, 2026-07-08]",
        )
    ):
        source = read_jsonl(root / "data/train" / f"night_{night:02d}.jsonl")[0]
        row = read_jsonl(bundle / "train" / f"night_{night:02d}.jsonl")[0]
        assert (row["row_id"], row["origin_night"], row["fact_id"]) == (
            f"n{night:02d}-000001",
            night,
            source["fact_id"],
        )
        assert row["messages"] == [
            {"role": "system", "content": clean.READER_SYSTEM},
            source["messages"][0],
            {"role": "assistant", "content": target},
        ]
    for original, frozen in zip(
        read_jsonl(root / "data/eval_expanded/night_02.jsonl"),
        read_jsonl(bundle / "eval/night_02.jsonl"),
    ):
        assert {key: frozen[key] for key in original} == original


def test_assignments_are_valid_deterministic_and_identical_for_slot_arms(corpus):
    root, bundle = corpus
    manifest = clean.prepare(root, bundle)
    rerun = bundle.with_name("second")
    assert clean.prepare(root, rerun) == manifest
    assert (rerun / "manifest.json").read_bytes() == (bundle / "manifest.json").read_bytes()
    for system in clean.TRAIN_SYSTEMS:
        assert manifest["assignments"][system]["0"] == manifest["assignments"]["shared"]["0"]
    assert clean.load_assignment(bundle, "frozen", 1) == clean.load_assignment(bundle, "base", 0) == []
    assert clean.load_assignment(bundle, "shared", 0) == clean.load_assignment(bundle, "fresh", 0)
    for night, expected in ((1, ["stable", "gone", "updated"]), (2, ["stable", "updated", "removed"])):
        current = expected[-1]
        seed = clean.SEED + night
        assert [r["fact_id"] for r in clean.load_assignment(bundle, "fresh", night)] == expected
        assert [r["fact_id"] for r in clean.load_assignment(bundle, "sequential", night)] == [current]
        assert manifest["assignments"]["slot_ce"][str(night)] == manifest["assignments"]["slot_aux"][str(night)]
        slot_ce = clean.load_assignment(bundle, "slot_ce", night)
        slot_aux = clean.load_assignment(bundle / "manifest.json", "slot_aux", night)
        assert slot_ce == slot_aux
        assert [r["fact_id"] for r in slot_ce] == [current] + random.Random(seed).sample(expected[:-1], 1)
        assert [r["replay"] for r in slot_ce] == [False, True]
        assignment = json.loads((bundle / manifest["assignments"]["slot_ce"][str(night)]).read_bytes())
        assert assignment["batch_order_seed"] == seed
        assert assignment["expected_updates"] == 1
        assert assignment["rows"] == [{k: row[k] for k in ("row_id", "replay")} for row in slot_ce]


def test_citations_include_later_valid_snapshots_and_signed_deletions(corpus):
    root, bundle = corpus
    clean.prepare(root, bundle)
    stable, removed = read_jsonl(bundle / "eval/night_02.jsonl")
    assert stable["origin_citation_exact"] == {"path": "guides/stable.mdx", "date": "2026-06-29"}
    assert stable["allowed_citations"] == [
        {"path": "guides/stable.mdx", "date": "2026-06-29", "evidence_kind": "registry_valid_snapshot", "origin": True},
        {
            "path": "guides/stable.mdx",
            "date": "2026-07-03",
            "evidence_kind": "registry_valid_snapshot",
            "origin": False,
        },
    ]
    assert removed["allowed_citations"] == [
        {
            "path": "gone.mdx",
            "date": "2026-07-08",
            "evidence_kind": "signed_deletion_diff",
            "origin": True,
            "night": 2,
            "diff_line_number": 7,
        },
    ]
    hashes = {}
    boundaries = clean._load_boundaries(root, hashes)
    facts = clean._index_facts(read_jsonl(root / "data/facts/registry.jsonl"), boundaries)
    assert [p["date"] for p in clean._citation_pairs(facts["expired"], 2, boundaries)] == ["2026-06-29"]
    no_deletion = [*boundaries[:2], replace(boundaries[2], deletions={}), boundaries[3]]
    assert clean._citation_pairs(facts["removed"], 2, no_deletion) == []
    assert clean._citation_pairs(facts["updated"], 0, boundaries) == []
    audited = clean.DELETION_CITATION_ANCHORS["removed"]
    for anchor in (
        replace(audited, line_number=6),
        replace(audited, path="other.mdx"),
        replace(audited, signed_line="+## Removed landmark"),
    ):
        assert clean._citation_pairs(facts["removed"], 2, boundaries, {"removed": anchor}) == []


def test_removed_behavior_claim_has_no_deletion_citation(corpus):
    root, _ = corpus
    boundaries = clean._load_boundaries(root, {})
    behavior = fact(
        "behavior",
        "gone.mdx",
        2,
        kind="removed",
        answer="Call tasks first, then wait for the results.",
        answer_before="Call tasks first, then wait for the results.",
    )
    original = eval_row(behavior, "new")
    original["question"] = "How do you run tasks in parallel?"
    facts = clean._index_facts([behavior], boundaries)
    training = clean._canonical_rows([train_row(behavior, boundaries[2].date)], facts, 2, set())
    (frozen,) = clean._freeze_eval([original], facts, 2, training, boundaries)
    assert boundaries[2].deletions["gone.mdx"]
    assert frozen["allowed_citations"] == []


@pytest.mark.parametrize("broken", ["collision", "legacy_answer", "duplicate_fact", "duplicate_row", "expired_eval"])
def test_invalid_inputs_never_reserve_output(corpus, broken):
    root, bundle = corpus
    train_path = root / "data/train/night_00.jsonl"
    eval_path = root / "data/eval_expanded/night_01.jsonl"
    registry_path = root / "data/facts/registry.jsonl"
    trained = read_jsonl(train_path)
    evaluations = read_jsonl(eval_path)
    registry = read_jsonl(registry_path)
    if broken == "collision":
        evaluations[0]["question"] = "  PARAPHRASE \t FOR Stable? "
        expected = "question collision"
    elif broken == "legacy_answer":
        trained[0]["messages"][1]["content"] += " "
        expected = "Legacy training answer mismatch"
    elif broken == "duplicate_fact":
        registry.append(registry[0])
        expected = "duplicate fact ID"
    elif broken == "duplicate_row":
        trained[0]["row_id"] = trained[1]["row_id"] = "old-row-id"
        expected = "duplicate source row ID"
    else:
        evaluations[0] = eval_row(registry[1])
        expected = "valid at night 1"
    write_jsonl(train_path, trained)
    write_jsonl(eval_path, evaluations)
    write_jsonl(registry_path, registry)
    with pytest.raises(ValueError, match=expected):
        clean.prepare(root, bundle)
    assert not bundle.exists()


def test_prepare_rejects_an_existing_output(corpus):
    root, bundle = corpus
    bundle.mkdir()
    sentinel = bundle / "keep.txt"
    sentinel.write_text("reserved elsewhere", encoding="utf-8")
    with pytest.raises(FileExistsError):
        clean.prepare(root, bundle)
    assert sentinel.read_text(encoding="utf-8") == "reserved elsewhere"


def test_load_assignment_rejects_changed_payload(corpus):
    root, bundle = corpus
    manifest = clean.prepare(root, bundle)
    path = bundle / manifest["assignments"]["fresh"]["1"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Bundle payload hash mismatch"):
        clean.load_assignment(bundle, "fresh", 1)


def test_panel_preserves_signed_evidence(corpus):
    root, bundle = corpus
    clean.prepare(root, bundle)
    (item,) = json.loads((bundle / "temporal_panel.json").read_bytes())
    assert item["qid"] == "new-updated"
    assert (item["reference"], item["old_reference"]) == ("Current updated", "Earlier updated")
    assert (item["old_line_number"], item["new_line_number"]) == (5, 6)
    assert (item["old_line"], item["new_line"]) == ('-model = "old"', '+model = "new"')
    assert item["hunk_header"] == "@@ -1 +1 @@ model"
    assert item["snapshot_revision"] == "rev-1"
    assert item["category"] == "example_model"
    assert item["evidence_verified_citations"] == [
        {"path": "updated.mdx", "date": "2026-07-03", "evidence_kind": "signed_change_diff"},
    ]


@pytest.mark.parametrize("broken", [{"old_number": 6}, {"path": "wrong.mdx"}, {"new_literal": '"other"'}])
def test_panel_rejects_wrong_sign_file_and_literal(corpus, monkeypatch, broken):
    root, bundle = corpus
    monkeypatch.setattr(clean, "PANEL_CHECKS", (replace(clean.PANEL_CHECKS[0], **broken),))
    with pytest.raises(ValueError, match="Invalid signed temporal-panel anchors"):
        clean.prepare(root, bundle)
    assert not bundle.exists()
