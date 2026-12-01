"""Freeze a bounded versioned QA ledger and its held-out question panel."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from memo_sleep.data import corpus

BUNDLE = Path("data/runs/clean-fixed-v1")
OUTPUT = Path("data/results/dynamic-memo-v2/comparison-v1/data.json")
BOUNDARIES = (0, 1, 4, 7)
FACT_LIMIT = {0: 42, 1: 18, 4: 22, 7: 28}
EVAL_LIMIT = {
    1: {"stable": 6, "new": 8},
    4: {"stable": 4, "new": 5, "stale_trap": 4},
    7: {"stable": 4, "new": 5, "stale_trap": 3, "rename": 3},
}
MEMORY_SYSTEM = (
    "You answer questions about versioned LangGraph documentation. Give the exact documented fact "
    "concisely. Respect the requested version. If the cutoff is later and the question asks about "
    "an earlier version, give the earlier documented value."
)
HISTORY = {
    "n1_fault-tolerance_05": (
        "Before the documented Python default-handler example changed, what was the RetryPolicy maximum-attempts argument?",
        "Before the archived change, how many attempts did the Python graph-defaults error-handler sample configure?",
        "`max_attempts=2`",
    ),
    "n1_streaming_04": (
        "Which model ID did the OpenAI example for turning streaming off use before the recorded docs update?",
        "Name the ChatOpenAI model shown in the earlier LangGraph sample for disabling streaming.",
        "`o1-preview`",
    ),
    "n4_stores_00": (
        "Before the documented store example changed, what call generated a memory key for store.put?",
        "Give the older Python expression used for the ID argument to store.put.",
        "`str(uuid.uuid4())`",
    ),
    "n4_use-graph-api_03": (
        "Before the configuration example was revised, where did the Python graph invocation place max_concurrency?",
        "What nesting did the old graph invocation sample show for the Python concurrency option?",
        "Inside the `configurable` dictionary in the invocation config.",
    ),
    "n4_add-memory_04": (
        "Which model ID appeared in the earlier JavaScript memory tutorial's ChatAnthropic examples for removing or trimming messages?",
        "Give the older ChatAnthropic model string in the JavaScript trimming and deletion examples.",
        "`claude-3-5-sonnet-20241022`",
    ),
    "n7_functional-api_05": (
        "Before the docs update, which page did the Functional API overview link to for recipes on resuming after an interrupt?",
        "Give the earlier path of the human-in-the-loop recipes linked by the Functional API overview.",
        "`/oss/langgraph/functional-api-human-in-the-loop`",
    ),
    "n7_deploy_01": (
        "What did the LangSmith button for creating a new cloud deployment say before it was renamed?",
        "Give the older button text for starting a new LangSmith cloud deployment.",
        "`+ New Deployment`",
    ),
    "n7_studio_01": (
        "Before the TypeScript email-agent example was updated, which model ID did it pass to createAgent?",
        "Give the earlier model option value shown for the TypeScript email agent in LangSmith Studio.",
        "`gpt-5.5`",
    ),
}


def stable_key(identifier: str) -> str:
    return hashlib.sha256(("memo-dynamic-v2/" + identifier).encode()).hexdigest()


def boundary_for(night: int) -> int:
    return next(boundary for boundary in BOUNDARIES if boundary >= night)


def build(bundle: Path = BUNDLE) -> dict:
    manifest_bytes = (bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)

    def verified(relative):
        return corpus._verified_payload(bundle, manifest, relative)

    registry = {row["fact_id"]: row for row in corpus._read_rows(verified("registry.jsonl"))}
    panel = json.loads(verified("temporal_panel.json"))
    evidence_anchors = {row["fact_id"]: row for row in panel}
    archive_rows = defaultdict(list)
    for night in range(8):
        for row in corpus._read_rows(verified(f"train/night_{night:02d}.jsonl")):
            archive_rows[row["fact_id"]].append(row)
    eval_rows = {}
    for night, limits in EVAL_LIMIT.items():
        frozen = corpus._read_rows(verified(f"eval/night_{night:02d}.jsonl"))
        selected = []
        for category, limit in limits.items():
            category_rows = [
                row for row in frozen if row["type"] == category and row["fact_id"] != "n1_use-graph-api_06"
            ]
            category_rows.sort(key=lambda row: (row["fact_id"] not in HISTORY, stable_key(row["qid"])))
            if len(category_rows) < limit:
                raise ValueError(f"Insufficient {category} questions at boundary {night}")
            selected.extend(category_rows[:limit])
        for row in panel:
            if row["night"] != night or row["fact_id"] not in HISTORY:
                continue
            question, _, reference = HISTORY[row["fact_id"]]
            selected.append(
                dict(
                    row,
                    qid=f"historical-{row['fact_id']}",
                    type="historical",
                    question=f"At the revision just before the {row['snapshot_date']} update, {question[0].lower() + question[1:]}",
                    reference=reference,
                    old_reference=row["reference"],
                    requested_version="before_update",
                    allowed_citations=row["evidence_verified_citations"],
                )
            )
        eval_rows[night] = selected

    required = {row["fact_id"] for rows in eval_rows.values() for row in rows}
    selected_ids = set()
    for night in BOUNDARIES:
        group = sorted(
            (
                fid
                for fid, fact in registry.items()
                if fid in archive_rows
                and fid != "n1_use-graph-api_06"
                and boundary_for(fact["valid_from"]) == night
                and corpus._valid_at(fact, night)
            ),
            key=lambda fid: (fid not in required, stable_key(fid)),
        )
        selected_ids.update(group[: FACT_LIMIT[night]])
    if not required <= selected_ids:
        raise ValueError(f"Required facts omitted by training quota: {sorted(required - selected_ids)}")

    def evidence(fid):
        fact, rows = registry[fid], archive_rows[fid]
        origin = fact["valid_from"]
        base = f"data/nights/night_{origin:02d}"
        snapshot = f"{base}/snapshot/{fact['file']}"
        source = snapshot if snapshot in manifest["input_hashes"] else f"{base}/diff.patch"
        record = {
            "path": fact["file"],
            "snapshot_revision": manifest["snapshot_revisions"][str(origin)],
            "source_artifact": source,
            "sha256": manifest["input_hashes"][source],
            "registry_kind": fact["kind"],
            "first_seen_date": rows[0]["source_date"],
        }
        if fid in evidence_anchors:
            anchor = evidence_anchors[fid]
            record["verified_signed_diff"] = {
                **{key: anchor[key] for key in ("old_line", "new_line", "old_line_number", "new_line_number")},
                "path": f"{base}/diff.patch",
                "sha256": manifest["input_hashes"][f"{base}/diff.patch"],
            }
        return record

    def training_row(fid, key, question, answer, mode):
        prev = archive_rows[fid][0]
        return {
            **{field: prev[field] for field in ("fact_id", "origin_night", "source_file", "source_date")},
            "row_id": key,
            "mode": mode,
            "evidence": evidence(fid),
            "messages": [
                {"role": "system", "content": MEMORY_SYSTEM},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
        }

    def reflections(night, date):
        active = []
        for fid in sorted(selected_ids):
            fact = registry[fid]
            if corpus._valid_at(fact, night):
                for row in archive_rows[fid][:2]:
                    question, answer = [message["content"] for message in row["messages"][1:]]
                    answer = answer.split(" [source: ", 1)[0]
                    active.append(
                        training_row(
                            fid,
                            row["row_id"],
                            f"As of {date}: {question}",
                            answer,
                            "current",
                        )
                    )
            if fid in HISTORY and fact["valid_from"] <= night:
                anchor = evidence_anchors[fid]
                _, written, answer = HISTORY[fid]
                active.append(
                    training_row(
                        fid,
                        f"history-{fid}",
                        f"Prior to the {anchor['snapshot_date']} update: {written}",
                        answer,
                        "historical",
                    )
                )
        return active

    stages = []
    dates = manifest["source_observation_dates"]
    for night in BOUNDARIES:
        fresh = reflections(night, dates[str(night)])
        questions = eval_rows.get(night, [])
        wake = [row for row in fresh if night and boundary_for(row["origin_night"]) == night]
        older = [row for row in fresh if night and boundary_for(row["origin_night"]) < night]
        older.sort(key=lambda row: stable_key(f"{night}/{row['row_id']}"))
        replay = older[: max(8, len(wake) // 4)] if night else []
        if not wake and night:
            raise ValueError(f"Missing wake rows at boundary {night}")
        required_pairs = {
            (row["fact_id"], "historical" if row["type"] == "historical" else "current") for row in questions
        }
        if not required_pairs <= {(row["fact_id"], row["mode"]) for row in fresh}:
            raise ValueError(f"Training and evaluation version mismatch at boundary {night}")
        normalized_questions = {corpus._normalize_question(row["question"]) for row in questions}
        for row in fresh:
            train_question = row["messages"][1]["content"].split(": ", 1)[1]
            if corpus._normalize_question(train_question) in normalized_questions:
                raise ValueError("Normalized evaluation question appears in training")
        if len({row["row_id"] for row in fresh}) != len(fresh) or len(fresh) > 240:
            raise ValueError(f"Invalid training ID inventory at boundary {night}")
        for row in [*questions, *fresh]:
            raw = row["question"] if "question" in row else row["messages"][1]["content"]
            if re.search(r"[\u0400-\u052f]", raw) or not re.search(r"[A-Za-z]", raw):
                raise ValueError(f"Unexpected question language at boundary {night}")
        stages.append(
            {
                "night": night,
                "date": dates[str(night)],
                "revision": manifest["snapshot_revisions"][str(night)],
                "fresh": fresh,
                "wake": wake,
                "replay": replay,
                "eval": questions,
            }
        )
    return {
        "protocol": "bounded archived-window comparison with versioned reference QA",
        "stages": stages,
        "provenance": {
            "bundle": str(bundle),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "sampling": "Freeze evaluation quotas by window and category, prioritize those fact IDs in the shared training ledger, then fill by stable hash",
            "scope": "Factual retention and update under held-out wording. Current questions reuse frozen wording. Historical questions use checked signed evidence and separately written questions.",
            "evidence": "Frozen bundle snapshot and diff artifact hashes. Signed anchors identify exact support for historical checks. Most current questions rely on registry references, not a new evidence audit.",
            "fact_quotas": FACT_LIMIT,
            "eval_quotas": EVAL_LIMIT,
        },
    }


def main() -> None:
    data = build()
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2).encode() + b"\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as pending:
        pending.write(raw)
        temp = Path(pending.name)
    try:
        try:
            os.link(temp, OUTPUT)
        except FileExistsError:
            if OUTPUT.read_bytes() != raw:
                raise ValueError(f"Frozen data differs from {OUTPUT}") from None
    finally:
        temp.unlink()
    for stage in data["stages"]:
        print(
            stage["night"],
            "fresh",
            len(stage["fresh"]),
            "wake",
            len(stage["wake"]),
            "replay",
            len(stage["replay"]),
            "eval",
            dict(Counter(row["type"] for row in stage["eval"])),
        )
    print(OUTPUT, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
