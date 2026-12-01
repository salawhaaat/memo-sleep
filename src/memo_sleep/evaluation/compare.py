"""Generate and grade a matched Executive comparison on the frozen v2 dataset."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from memo_sleep.data.ledger import MEMORY_SYSTEM
from memo_sleep.evaluation import evaluate, executive_pilot
from memo_sleep.experiments import night_zero
from memo_sleep.memory import checkpoints
from memo_sleep.memory.tokenization import generation_prefix

ROOT = Path("data/results/dynamic-memo-v2/comparison-v1").resolve()
BUNDLE = Path("data/runs/clean-fixed-v1")
MEMORY = ("fresh", "sleep", "continual")
ARMS = (*MEMORY, "rag", "executive_only")
CONTEXT = 768
PLANNER = (
    "Write two short questions that would help answer the request. Keep literal API names. "
    "Put one question on each line. Do not propose an answer or an identifier not in the request."
)
FINAL = (
    "Answer the LangGraph question concisely and preserve exact technical names. "
    "Tool evidence may be wrong or incomplete. Prefer the current revision when asked for a "
    "current value. In Git diffs plus marks additions and minus marks removals. "
    "If support is available, cite it using [source: relative/path, YYYY-MM-DD]. "
    "If you cannot answer, say you do not know."
)


def frozen_data():
    path = ROOT / "data.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    if "payload" in data:
        data, _ = evaluate._read(path)
    stages = data["stages"]
    evaluate.require(len(stages) >= 3 and stages[0]["night"] == 0, "Invalid stage schedule")
    identifiers = [(stage["night"], row["qid"]) for stage in stages for row in stage["eval"]]
    evaluate.require(bool(identifiers) and len(identifiers) == len(set(identifiers)), "Invalid eval inventory")
    return data, checkpoints.file_sha256(path)


def rows(data):
    return [(stage, row) for stage in data["stages"] if stage["night"] > 0 for row in stage["eval"]]


def item_key(stage, item):
    return f"{stage['night']:02d}-{evaluate.digest(item['qid'])[:20]}"


def answer_path(stage, item, arm):
    return ROOT / "answers" / arm / (item_key(stage, item) + ".json")


def prompt_for(stage, item):
    date = stage.get("date") or item["snapshot_date"]
    return f"Documentation date: {date}\nQuestion: {item['question']}"


def decode(reader, system, prompts, *, limit):
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = reader
    messages = [[{"role": "system", "content": system}, {"role": "user", "content": prompt}] for prompt in prompts]
    encoded = [generation_prefix(tokenizer, message) for message in messages]
    started = time.perf_counter()
    generated = batch_generate(
        model,
        tokenizer,
        encoded,
        max_tokens=limit,
        sampler=make_sampler(temp=0),
        prefill_batch_size=3,
        completion_batch_size=6,
        return_token_ids=True,
    )
    elapsed = time.perf_counter() - started
    return [
        {
            "prompt": prompt,
            "prompt_tokens": len(ids),
            "text": evaluate._strip_think(text),
            "tokens": len(token_ids),
            "batch_seconds": elapsed,
            "batch_size": len(prompts),
        }
        for prompt, ids, text, token_ids in zip(prompts, encoded, generated.texts, generated.token_ids, strict=True)
    ]


def pack(tokenizer, replies):
    """Allocate the same evidence ceiling per arm and reserve space for both calls."""
    excerpts = []
    for reply in replies:
        tokens = tokenizer.encode(reply, add_special_tokens=False)
        excerpts.append(reply if len(tokens) <= CONTEXT // 2 else tokenizer.decode(tokens[: CONTEXT // 2]))
    result = "\n\n".join(excerpts)
    tokens = tokenizer.encode(result, add_special_tokens=False)
    return tokenizer.decode(tokens[:CONTEXT]) if len(tokens) > CONTEXT else result


def render_evidence(tokenizer, query, evidence, fallback_date):
    sections = []
    for entry in evidence:
        header = (
            f"{entry['kind']} | {entry['path']} | {entry.get('observation_date', fallback_date)}"
            f" | {entry['revision'][:12]}"
        )
        tokens = tokenizer.encode(entry["excerpt"], add_special_tokens=False)
        sections.append(header + "\n" + tokenizer.decode(tokens[:145]))
    return query + "\n" + "\n".join(sections)


def verified_checkpoint(arm, night, data_sha):
    directory = ROOT / "fit" / f"{arm}-{night}"
    marker = directory / "complete.json"
    saved = json.loads(marker.read_text())
    record = saved.get("payload", saved)
    config = directory / "adapter" / "slots_config.json"
    weights = directory / "adapter" / "slot_00.safetensors"
    evaluate.require(
        weights.is_file() and config.is_file() and not (directory / "adapter" / "slot_01.safetensors").exists(),
        "Expected a persistent-only checkpoint",
    )
    evaluate.require(record["arm"] == arm and record["night"] == night, "Fit marker identity mismatch")
    evaluate.require(record["inputs_sha256"] == data_sha, "Fit used a different frozen dataset")
    checkpoints.verify_checkpoint(directory / "adapter", record["checkpoint"], saved_slots=1)
    return (
        directory / "adapter",
        record,
        {
            "marker": checkpoints.file_sha256(marker),
            "tensor": checkpoints.file_sha256(weights),
            "config": checkpoints.file_sha256(config),
        },
    )


def generate(data, data_sha):
    import mlx.core as mx

    from memo_sleep.search.hybrid import HybridRetriever

    model_record = night_zero.resolve_cached_model(night_zero.load_bundle(BUNDLE).manifest["model"])
    cases = rows(data)
    checkpoints = {}
    for stage in data["stages"]:
        if stage["night"] > 0:
            for arm in MEMORY:
                checkpoints[arm, stage["night"]] = verified_checkpoint(arm, stage["night"], data_sha)
    evaluate._publish(
        ROOT / "evaluation-protocol.json",
        {
            "data_sha256": data_sha,
            "code_sha256": checkpoints.file_sha256(Path(__file__)),
            "checkpoints": {f"{arm}-{n}": result[2] for (arm, n), result in checkpoints.items()},
            "settings": {
                "arms": ARMS,
                "evidence_tokens": CONTEXT,
                "plan": PLANNER,
                "memory": MEMORY_SYSTEM,
                "final": FINAL,
                "memory_tokens": 56,
                "answer_tokens": 96,
            },
            "base": {field: model_record[field] for field in ("id", "revision")},
        },
    )

    def release():
        gc.collect()
        mx.clear_cache()

    plan_path = ROOT / "plans.json"
    if plan_path.exists():
        plans, _ = evaluate._read(plan_path)
    else:
        executive = evaluate._load_reader(model_record, None)
        plans = {}
        for start in range(0, len(cases), 8):
            batch = cases[start : start + 8]
            outputs = decode(executive, PLANNER, [prompt_for(s, i) for s, i in batch], limit=64)
            for (stage, item), output in zip(batch, outputs, strict=True):
                original = item["question"]
                followups = executive_pilot.queries(output["text"], original)
                followup = next((query for query in followups if query != original), original)
                plans[item_key(stage, item)] = {**output, "queries": [original, followup]}
        evaluate._publish(plan_path, plans)
        del executive
        release()
        print(f"Frozen shared queries for {len(plans)} items", flush=True)

    for (arm, night), (checkpoint, _, _) in checkpoints.items():
        path = ROOT / "tools" / f"{arm}-{night}.json"
        if path.exists():
            evaluate._read(path)
            continue
        reader = evaluate._load_reader(model_record, {"paths": {"adapter": str(checkpoint)}})
        per_stage = [(s, i) for s, i in cases if s["night"] == night]
        job = []
        for s, i in per_stage:
            date = s.get("date") or i["snapshot_date"]
            scope = f"Prior to the {date} update" if i["type"] == "historical" else f"As of {date}"
            key = item_key(s, i)
            job.extend((key, f"{scope}: {query}") for query in plans[key]["queries"])
        values = defaultdict(list)
        for start in range(0, len(job), 8):
            batch = job[start : start + 8]
            outputs = decode(reader, MEMORY_SYSTEM, [prompt for _, prompt in batch], limit=56)
            for (key, _), output in zip(batch, outputs, strict=True):
                values[key].append(output)
        evaluate._publish(path, values)
        del reader
        release()
        print(f"Saved {arm} memory replies at window {night}", flush=True)

    retriever = None
    executive = evaluate._load_reader(model_record, None)
    tokenizer = executive[1]
    for stage in data["stages"]:
        night = stage["night"]
        if night == 0:
            continue
        per_stage = [(s, i) for s, i in cases if s["night"] == night]
        for arm in ARMS:
            pending = [(s, i) for s, i in per_stage if not answer_path(s, i, arm).exists()]
            if not pending:
                continue
            if arm in MEMORY:
                tool, _ = evaluate._read(ROOT / "tools" / f"{arm}-{night}.json")
            elif arm == "rag" and retriever is None:
                retriever = HybridRetriever()
            prompts, traces = [], []
            for s, i in pending:
                key = item_key(s, i)
                prompt = prompt_for(s, i)
                source_rows = []
                if arm in MEMORY:
                    replies = [row["text"] for row in tool[key]]
                elif arm == "rag":
                    source_rows = [retriever.retrieve(night, query) for query in plans[key]["queries"]]
                    replies = [
                        render_evidence(tokenizer, query, evidence, s.get("date"))
                        for query, evidence in zip(plans[key]["queries"], source_rows, strict=True)
                    ]
                else:
                    replies = []
                if replies:
                    prompt += "\n\nTool replies:\n" + pack(tokenizer, replies)
                prompts.append(prompt)
                traces.append(source_rows)
            for start in range(0, len(pending), 6):
                results = decode(executive, FINAL, prompts[start : start + 6], limit=96)
                batch = pending[start : start + 6]
                for index, ((s, item), result) in enumerate(zip(batch, results, strict=True), start):
                    body, citation = evaluate.score_citations(result["text"], item)
                    evaluate._publish(
                        answer_path(s, item, arm),
                        {
                            "item": item,
                            "arm": arm,
                            "night": night,
                            "answer": result,
                            "sources": traces[index],
                            "semantic_body": body,
                            "citation": citation,
                            "semantic_case_id": evaluate.digest(evaluate.semantic_case(item, body)),
                        },
                    )
            print(f"Finished {arm} answers at window {night}", flush=True)


def export(data):
    records = {}
    for s, i in rows(data):
        for arm in ARMS:
            record, checksum = evaluate._read(answer_path(s, i, arm))
            records[f"{arm}-{item_key(s, i)}"] = record, checksum
    links, batches = evaluate._grader_batches(records)
    for batch in batches.values():
        batch.update(provider="claude-code", model="sonnet", reasoning="medium")
    evaluate._publish(ROOT / "grading" / "manifest.json", {"links": links, "batches": batches})
    for name, batch in batches.items():
        evaluate._publish(
            ROOT / "grading" / "blinded" / f"{name}.json",
            {key: batch[key] for key in ("system", "prompt", "prompt_sha256")},
        )
    print(f"Exported {len(batches)} batches for {len(records)} answer rows", flush=True)
    return records, links, batches


def report(data, data_sha):
    records, links, batches = export(data)
    labels = {}
    for name, batch in batches.items():
        raw = json.loads((ROOT / "grading" / "responses" / f"{name}.json").read_text())
        evaluate.require(not raw.get("is_error"), f"Grader API failed for {name}")
        labels.update(evaluate._graded_labels(raw["result"], batch))
    scores = defaultdict(Counter)
    correct = defaultdict(set)
    joint_citations = Counter()
    for key, (row, _) in records.items():
        label = labels[links[key]]["label"]
        for group in ("all", f"night-{row['night']}", f"type-{row['item']['type']}"):
            scores[row["arm"], group][label] += 1
        if label == "correct":
            correct[row["arm"]].add((row["night"], row["item"]["qid"]))
            joint_citations[row["arm"]] += int(row["citation"]["citation_registry_valid"])
    pairs = {}
    for left, right in (("sleep", "fresh"), ("sleep", "continual"), ("rag", "fresh"), ("rag", "sleep")):
        pairs[f"{left}:{right}"] = {
            "both": len(correct[left] & correct[right]),
            "left_only": len(correct[left] - correct[right]),
            "right_only": len(correct[right] - correct[left]),
        }
    fits = {}
    for stage in data["stages"]:
        if stage["night"] > 0:
            for arm in MEMORY:
                _, fit, _ = verified_checkpoint(arm, stage["night"], data_sha)
                fits[f"{arm}-{stage['night']}"] = fit
    summary = {
        "questions": len(rows(data)),
        "answers": len(records),
        "semantic_cases": len(labels),
        "scores": {f"{arm}/{group}": dict(value) for (arm, group), value in scores.items()},
        "correct_with_registry_valid_citation": dict(joint_citations),
        "paired": pairs,
        "fits": fits,
    }
    evaluate._publish(ROOT / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("questions", "answers", "semantic_cases", "paired")}, indent=2))
    for arm in ARMS:
        print(arm, dict(scores[arm, "all"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "export", "report"))
    args = parser.parse_args()
    data, checksum = frozen_data()
    if args.phase == "generate":
        with checkpoints.reserve_gpu(ROOT):
            generate(data, checksum)
    elif args.phase == "export":
        export(data)
    else:
        report(data, checksum)


if __name__ == "__main__":
    main()
