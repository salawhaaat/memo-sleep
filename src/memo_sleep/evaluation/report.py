"""Summarize verified clean experiment artifacts."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from memo_sleep.data import corpus
from memo_sleep.evaluation.evaluate import _publish, _unarchived, digest, require
from memo_sleep.memory.checkpoints import read_json


def _counts(rows):
    counts = Counter(label for _, label in rows)
    return {
        "answers": len(rows),
        **{label: counts[label] for label in ("correct", "stale", "wrong")},
        "old_reference_eligible": sum(row["item"]["old_reference"] is not None for row, _ in rows),
        "origin_exact": sum(row["citation"]["origin_citation_exact"] for row, _ in rows),
        "proxy_eligible": sum(row["citation"]["registry_citation_eligible"] for row, _ in rows),
        "proxy_valid": sum(row["citation"]["citation_registry_valid"] for row, _ in rows),
        "correct_and_proxy_valid": sum(
            label == "correct" and row["citation"]["citation_registry_valid"] for row, label in rows
        ),
        "signed_checks": sum(row["citation"]["citation_evidence_verified"] is not None for row, _ in rows),
        "correct_and_signed_pair": sum(
            label == "correct" and row["citation"]["citation_evidence_verified"] is True for row, label in rows
        ),
    }


def _paired(before, after):
    require(before.keys() == after.keys() and before, "Paired question inventory differs")
    transitions = Counter((before[qid], after[qid]) for qid in before)
    retained = transitions[True, True]
    lost = transitions[True, False]
    gained = transitions[False, True]
    return {
        "pairs": len(before),
        "retained_correct": retained,
        "lost_correct": lost,
        "gained_correct": gained,
        "both_incorrect": transitions[False, False],
        "difference_pp": 100 * (gained - lost) / len(before),
    }


def _training(run):
    stages = []
    for stage, info in sorted(run.stages.items(), key=lambda pair: (pair[0].night, pair[0].system)):
        record = info["record"]
        metrics = read_json(Path(record["artifacts"]["metrics"]["path"]))
        stats = metrics["stats"]
        complete = Path(info["complete"]["path"]).stat()
        log = Path(record["paths"]["result"], "stage.log").stat()
        start = getattr(log, "st_birthtime", None)
        checkpoint = record["checkpoint"]
        saved_bytes = sum(
            Path(file["path"]).stat().st_size for file in (checkpoint["config"], *checkpoint["slots"].values())
        )
        stages.append(
            dict(
                system=stage.system,
                night=stage.night,
                updates=stats["steps"],
                examples=stats["total_examples_seen"],
                optimizer_seconds=metrics["wall_seconds"],
                supervised_tokens=sum(row["supervised_tokens"] for row in metrics["exposures"]),
                stage_wall_seconds=None if start is None else complete.st_mtime - start,
                peak_gib=stats["peak_gb"],
                active_parameters=stats["trainable"] * info["active"]["n_active"],
                saved_bytes=saved_bytes,
            )
        )
    totals = {}
    for system in ("shared", *corpus.TRAIN_SYSTEMS):
        rows = [row for row in stages if row["system"] == system]
        totals[system] = {
            key: sum(row[key] for row in rows)
            for key in ("updates", "examples", "supervised_tokens", "optimizer_seconds")
        }
        totals[system].update(
            stage_wall_seconds=(
                sum(row["stage_wall_seconds"] for row in rows)
                if all(row["stage_wall_seconds"] is not None for row in rows)
                else None
            ),
            peak_gib=max(row["peak_gib"] for row in rows),
            final_active_parameters=rows[-1]["active_parameters"],
            final_saved_bytes=rows[-1]["saved_bytes"],
            cumulative_saved_bytes=sum(row["saved_bytes"] for row in rows),
        )
    return stages, totals


def summarize(run, grader, grading):
    groups = defaultdict(list)
    stable = defaultdict(dict)
    surviving = defaultdict(dict)
    temporal = defaultdict(dict)
    temporal_joint = defaultdict(dict)
    evaluation_cost = defaultdict(Counter)
    for key, (row, _) in run.answers.items():
        label = grader.labels[grader.links[key]]["label"]
        item, arm, night = row["item"], row["arm"], row["eval_night"]
        qid = item["qid"]
        cost = evaluation_cost[arm]
        cost["answers"] += 1
        cost["logical_returned_tokens"] += row["returned_token_count"]
        cost["logical_prompt_tokens"] += row["prompt_token_count"]
        if row["generated_here"]:
            cost["unique_generations"] += 1
            cost["generation_seconds"] += row["generation_seconds"]
            cost["generated_returned_tokens"] += row["returned_token_count"]
            cost["generated_prompt_tokens"] += row["prompt_token_count"]
        if row["retrieval"] is not None:
            cost["query_seconds"] += row["retrieval"]["query_seconds"]
        if row["mode"] == "primary":
            for group in (
                f"{arm}/all/all",
                f"{arm}/{night}/all",
                f"{arm}/{night}/{item['type']}",
                f"{arm}/all/{item['type']}",
            ):
                groups[group].append((row, label))
            if item["type"] == "stable":
                stable[arm, night][qid] = label == "correct"
            if item["source_night"] == 1 and item["type"] != "stable":
                identity = (item["fact_id"], item["question"], item["reference"])
                surviving[arm, night][identity] = label == "correct"
        if row["citation"]["citation_evidence_verified"] is not None:
            mode = row["mode"]
            for category in ("all", item["category"]):
                groups[f"{arm}/{mode}/signed/{category}"].append((row, label))
            key_at_night = (night, qid)
            temporal[arm, mode][key_at_night] = label == "correct"
            temporal_joint[arm, mode][key_at_night] = (
                label == "correct" and row["citation"]["citation_evidence_verified"]
            )
    retention = {}
    for arm in ("base", "frozen", *corpus.TRAIN_SYSTEMS):
        for night in (1, 4, 7):
            # Pair the original IDs across nights, excluding later-only stable questions.
            before = stable[arm, 0]
            require(len(before) == 30, "Expected thirty original stable questions")
            after = stable[arm, night]
            require(before.keys() <= after.keys(), f"Missing original stable questions in {arm} night {night}")
            retention[f"{arm}/0->{night}"] = _paired(before, {qid: after[qid] for qid in before})
    changes = {}
    for arm in corpus.TRAIN_SYSTEMS:
        before, after = (arm, "temporal_before"), (arm, "primary")
        changes[arm] = {
            "content": _paired(temporal[before], temporal[after]),
            "content_and_signed_pair": _paired(temporal_joint[before], temporal_joint[after]),
        }
    persistence = {}
    for arm, night in sorted(surviving):
        if night <= 1:
            continue
        before, after = surviving[arm, 1], surviving[arm, night]
        common = before.keys() & after.keys()
        if common:
            persistence[f"{arm}/night-1 changes/1->{night}"] = _paired(
                {key: before[key] for key in common}, {key: after[key] for key in common}
            )
    stages, training = _training(run)
    return {
        "bundle": run.bundle.record,
        "protocol_sha256": run.protocol_sha,
        "grading": grading,
        "answers_sha256": digest(run.answer_manifest()),
        "counts": {key: _counts(rows) for key, rows in groups.items()},
        "stable_pairs": retention,
        "temporal_pairs": changes,
        "surviving_change_pairs": persistence,
        "training_stages": stages,
        "training_totals": training,
        "evaluation_cost": {key: dict(value) for key, value in evaluation_cost.items()},
        "retrieval_index_cost": {key: row["build_seconds"] for key, (row, _) in run.index_builds.items()},
    }


def _fraction(count, total):
    return f"{count}/{total}" if total else "n/a (0 eligible)"


def markdown(report):
    lines = [
        "# Clean eight-night direct-QA experiment",
        "",
        "One training seed and one blinded semantic judge. Some questions share facts or repeat across nights.",
        "Registry citation validity uses eligible path and observation-date pairs as a proxy. Two night-7 items per arm lack eligible pairs.",
        "The signed panel uses nine checks backed by repository diffs.",
        "",
        "## Held-out answers",
        "",
        "| Arm / night / question type | Correct | Stale among eligible | Wrong | Origin date and file | Valid registry pair | Correct + valid registry pair |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    signed = []
    for group, row in sorted(report["counts"].items()):
        if "/signed/" in group:
            signed.append((group, row))
            continue
        total, eligible = row["answers"], row["proxy_eligible"]
        values = (
            _fraction(row["correct"], total),
            _fraction(row["stale"], row["old_reference_eligible"]),
            _fraction(row["wrong"], total),
            _fraction(row["origin_exact"], total),
            _fraction(row["proxy_valid"], eligible),
            _fraction(row["correct_and_proxy_valid"], eligible),
        )
        lines.append("| " + " | ".join((group, *values)) + " |")
    lines += [
        "",
        "## Signed change panel",
        "",
        "| Arm / window / category | Correct | Correct + verified pair |",
        "| --- | ---: | ---: |",
    ]
    for group, row in signed:
        lines.append(
            f"| {group} | {row['correct']}/{row['signed_checks']} | "
            f"{row['correct_and_signed_pair']}/{row['signed_checks']} |"
        )
    lines += [
        "",
        "## Paired outcomes",
        "",
        "| Comparison | Pairs | Retained correct | Lost correct | Gained correct | Change (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    comparisons = report["stable_pairs"] | report["surviving_change_pairs"]
    comparisons.update(
        {
            f"{arm}/temporal/{metric}": row
            for arm, metrics in report["temporal_pairs"].items()
            for metric, row in metrics.items()
        }
    )
    for group, row in sorted(comparisons.items()):
        lines.append(
            f"| {group} | {row['pairs']} | {row['retained_correct']} | {row['lost_correct']} | "
            f"{row['gained_correct']} | {row['difference_pp']:+.1f} |"
        )
    lines += [
        "",
        "## Training and evaluation cost",
        "",
        "Shared night 0 appears once. The base and text arms have no adapter fit. Frozen uses shared night 0 only. "
        "The table shows subsequent fits separately. Stage wall time spans log creation through completion-marker creation. "
        "Slot arms grow from one active adapter slot to eight.",
        "",
        "| Fits | Updates | Examples | Supervised tokens | Optimizer s | Stage wall s | Peak GiB | Final active parameters | Final saved bytes | Cumulative saved bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, row in sorted(report["training_totals"].items()):
        wall = "n/a" if row["stage_wall_seconds"] is None else f"{row['stage_wall_seconds']:.1f}"
        lines.append(
            f"| {arm} | {row['updates']} | {row['examples']} | {row['supervised_tokens']} | "
            f"{row['optimizer_seconds']:.1f} | {wall} | {row['peak_gib']:.2f} | "
            f"{row['final_active_parameters']} | {row['final_saved_bytes']} | {row['cumulative_saved_bytes']} |"
        )
    lines += [
        "",
        "Each unique generation is charged once to the arm that first generated it. Answer counts include cache hits.",
        "",
        "| Arm | Answers | Unique generations | Generation s | Generated prompt tokens | Returned tokens from unique generations | Query s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, row in sorted(report["evaluation_cost"].items()):
        lines.append(
            f"| {arm} | {row['answers']} | {row.get('unique_generations', 0)} | "
            f"{row.get('generation_seconds', 0):.1f} | {row.get('generated_prompt_tokens', 0)} | "
            f"{row.get('generated_returned_tokens', 0)} | {row.get('query_seconds', 0):.2f} |"
        )
    lines.extend(["", "Index build times and per-stage training costs are in `summary.json`."])
    return "\n".join(lines) + "\n"


def publish(run, grader, grading):
    # The public report stage validates all checkpoints, answers and grading before calling this.
    report = summarize(run, grader, grading)
    directory = run.report_dir
    require(_unarchived(directory) == directory, "Report path redirects")
    text = markdown(report)
    _publish(directory / "summary.json", report)
    path = directory / "RESULTS.md"
    require(not path.is_symlink(), "Report file redirects")
    if path.exists():
        require(path.read_text() == text, "Existing Markdown report differs")
    else:
        path.write_text(text, encoding="utf-8")
