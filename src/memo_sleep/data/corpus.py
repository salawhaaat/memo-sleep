"""Freeze the direct-QA corpus, training assignments, and citation evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from memo_sleep.data.nights import DOCS_PATH
from memo_sleep.data.synth import train_answer

READER_SYSTEM = (
    "Answer concisely. Preserve exact technical names. Cite a documentation snapshot "
    "that supports your answer as `[source: relative/path.mdx, YYYY-MM-DD]`. If you "
    "cannot support an answer, say you do not know."
)
RUN_ID = "clean-fixed-v1"
MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
MODEL_REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
SEED = 20261129
BATCH_SIZE = 8
NIGHT_ZERO_DATE = "2026-06-29"
TRAIN_SYSTEMS = ("fresh", "sequential", "slot_ce", "slot_aux")
NO_TRAIN_SYSTEMS = ("base", "frozen")
HYPERPARAMETERS = {
    "epochs": 1,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation_steps": 1,
    "rank": 64,
    "alpha": 128,
    "scale": 2,
    "projections": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "layers": "all_decoder_layers",
    "slot_dtype": "float32",
    "dropout": 0,
    "optimizer": "AdamW",
    "optimizer_reset_each_night": True,
    "learning_rate": 0.0001,
    "weight_decay": 0,
    "gradient_checkpointing": True,
    "max_seq_length": 1024,
    "slot_0_seed": SEED,
    "new_slot_seed_base": SEED,
    "auxiliary": {
        "ce_weight": 1,
        "js_weight": 0.1,
        "temperature": 1,
        "mixture": 0.5,
        "source_window_tokens": 384,
        "completion": "gold",
    },
    "generation": {"temperature": 0, "max_tokens": 128},
}

# New rows, fresh rows, older replay rows, then fresh/sequential/slot updates.
NIGHT_SCHEDULE = (
    (1428, 1428, 0, 179, 179, 179),
    (93, 1518, 31, 190, 12, 16),
    (66, 1575, 22, 197, 9, 11),
    (114, 1686, 38, 211, 15, 19),
    (105, 1785, 35, 224, 14, 18),
    (159, 1902, 53, 238, 20, 27),
    (546, 2160, 182, 270, 69, 91),
    (313, 2236, 105, 280, 40, 53),
)
EVAL_COUNTS = {0: 30, 1: 60, 4: 85, 7: 104}


@dataclass(frozen=True)
class DeletionAnchor:
    night: int
    path: str
    line_number: int
    signed_line: str


DELETION_CITATION_ANCHORS = {
    "n7_choosing-apis_00": DeletionAnchor(
        7,
        "choosing-apis.mdx",
        134,
        "-title: Choosing between Graph and Functional APIs",
    ),
    "n7_functional-api-human-in-the-loop_00": DeletionAnchor(
        7,
        "functional-api-human-in-the-loop.mdx",
        388,
        "-title: Add human-in-the-loop with the Functional API",
    ),
    "n7_functional-api-memory_00": DeletionAnchor(
        7,
        "functional-api-memory.mdx",
        474,
        "-title: Add memory with the Functional API",
    ),
    "n7_functional-api-streaming_00": DeletionAnchor(
        7,
        "functional-api-streaming.mdx",
        669,
        "-title: Stream with the Functional API",
    ),
    "n7_functional-api-streaming_02": DeletionAnchor(
        7,
        "functional-api-streaming.mdx",
        712,
        "-## Stream values",
    ),
    "n7_functional-api-workflows_00": DeletionAnchor(
        7,
        "functional-api-workflows.mdx",
        834,
        "-title: Compose Functional API workflows",
    ),
}


@dataclass(frozen=True)
class PanelCheck:
    fact_id: str
    night: int
    path: str
    old_number: int
    new_number: int
    old_literal: str
    new_literal: str
    change_family: str
    category: str
    change: str


PANEL_CHECKS = (
    PanelCheck(
        "n1_fault-tolerance_05",
        1,
        "fault-tolerance.mdx",
        96,
        98,
        "RetryPolicy(max_attempts=2)",
        "RetryPolicy(max_attempts=3)",
        "retry_attempts",
        "example_code",
        "Default-handler example increases maximum attempts.",
    ),
    PanelCheck(
        "n1_use-graph-api_06",
        1,
        "use-graph-api.mdx",
        529,
        530,
        'Literal["my_other_node"]',
        'Literal["other_subgraph"]',
        "return_annotation",
        "example_code",
        "Python return annotation changes its Literal.",
    ),
    PanelCheck(
        "n1_streaming_04",
        1,
        "streaming.mdx",
        449,
        450,
        '"o1-preview"',
        '"gpt-5.5"',
        "model_id",
        "example_model",
        "Python example disabling streaming changes model ID.",
    ),
    PanelCheck(
        "n4_stores_00",
        4,
        "stores.mdx",
        530,
        531,
        "str(uuid.uuid4())",
        "str(uuid7())",
        "memory_id",
        "example_code",
        "Python store memory example changes the ID constructor.",
    ),
    PanelCheck(
        "n4_use-graph-api_03",
        4,
        "use-graph-api.mdx",
        780,
        781,
        '{"configurable": {"max_concurrency": 10}}',
        '{"max_concurrency": 10})',
        "config_nesting",
        "example_code",
        "Python invocation moves max_concurrency to top-level config.",
    ),
    PanelCheck(
        "n4_add-memory_04",
        4,
        "add-memory.mdx",
        181,
        182,
        '"claude-3-5-sonnet-20241022"',
        '"claude-sonnet-4-6"',
        "model_id",
        "example_model",
        "JavaScript ChatAnthropic example changes model ID.",
    ),
    PanelCheck(
        "n7_functional-api_05",
        7,
        "functional-api.mdx",
        1019,
        1020,
        "/oss/langgraph/functional-api-human-in-the-loop",
        "/oss/langgraph/interrupts",
        "recipe_link",
        "documentation_link",
        "Resume recipe links to the Interrupts page.",
    ),
    PanelCheck(
        "n7_deploy_01",
        7,
        "deploy.mdx",
        233,
        235,
        "**+ New Deployment**",
        "**+ Agent Server**",
        "button_label",
        "deployment_ui",
        "Deployment creation button is relabeled.",
    ),
    PanelCheck(
        "n7_studio_01",
        7,
        "studio.mdx",
        1951,
        1952,
        '"gpt-5.5"',
        '"gpt-6.1-sol"',
        "model_id",
        "example_model",
        "TypeScript email agent example changes model ID.",
    ),
)
DIFF_FILE = re.compile(r"diff --git a/(.+?) b/(.+)")
DIFF_HUNK = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@(?: .*)?")


@dataclass(frozen=True)
class SignedLine:
    old_path: str
    new_path: str
    hunk_number: int
    hunk_header: str
    raw: str


@dataclass(frozen=True)
class Boundary:
    date: str
    revision: str
    snapshot_paths: set[str]
    signed_lines: dict[int, SignedLine]
    deletions: dict[str, set[int]]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(data) -> bytes:
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def _read_rows(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def _read_input(root: Path, relative: str, hashes: dict[str, str]) -> bytes:
    data = (root / relative).read_bytes()
    hashes[relative] = sha256(data)
    return data


def _iso_date(value: str) -> str:
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError(f"Invalid ISO observation date {value!r}")
    return value


def _night_name(night: int) -> str:
    return f"night_{night:02d}"


def _parse_diff(diff: bytes) -> tuple[dict[int, SignedLine], dict[str, set[int]]]:
    signed_lines, deletions = {}, {}
    old_path = new_path = hunk = ""
    deleted_mode = old_header_matches = new_header_is_null = deletion_hunk = False
    old_left = new_left = hunk_number = 0
    prefix = f"{DOCS_PATH}/"
    for number, line in enumerate(diff.decode("utf-8").split("\n"), 1):
        if line == r"\ No newline at end of file":
            continue
        if old_left or new_left:
            sign = line[:1]
            if sign not in (" ", "-", "+") or (sign != "+" and not old_left) or (sign != "-" and not new_left):
                raise ValueError(f"Invalid git diff hunk at line {number}")
            old_left -= sign != "+"
            new_left -= sign != "-"
            if sign != " ":
                signed_lines[number] = SignedLine(old_path, new_path, hunk_number, hunk, line)
            if sign == "-" and deletion_hunk:
                deletions.setdefault(old_path, set()).add(number)
            continue
        if line.startswith("diff --git "):
            match = DIFF_FILE.fullmatch(line)
            if match is None or any(not path.startswith(prefix) for path in match.groups()):
                raise ValueError(f"Invalid git diff file header at line {number}: {line}")
            old_path, new_path = (path.removeprefix(prefix) for path in match.groups())
            deleted_mode = old_header_matches = new_header_is_null = False
        elif line.startswith("deleted file mode "):
            deleted_mode = old_path == new_path
        elif line.startswith("--- "):
            old_header_matches = line == f"--- a/{prefix}{old_path}"
        elif line.startswith("+++ "):
            new_header_is_null = line == "+++ /dev/null"
        elif line.startswith("@@ "):
            match = DIFF_HUNK.fullmatch(line)
            if not old_path or match is None:
                raise ValueError(f"Invalid git diff hunk header at line {number}: {line}")
            old_left, new_left = (int(count) if count is not None else 1 for count in match.groups())
            deletion_hunk = deleted_mode and old_header_matches and new_header_is_null and new_left == 0
            hunk_number, hunk = number, line
    if old_left or new_left:
        raise ValueError("Unterminated git diff hunk")
    return signed_lines, deletions


def _load_boundaries(root: Path, hashes: dict[str, str]) -> list[Boundary]:
    boundaries = []
    if (root / "data/nights/index.json").is_file():
        _read_input(root, "data/nights/index.json", hashes)
    for n in range(len(NIGHT_SCHEDULE)):
        folder = f"data/nights/{_night_name(n)}"
        meta = json.loads(_read_input(root, f"{folder}/meta.json", hashes))
        if meta["night"] != n or not meta["end_rev"]:
            raise ValueError(f"Invalid metadata for night {n}")
        observation_date = NIGHT_ZERO_DATE if n == 0 else _iso_date((meta["end_date"] or "")[:10])
        if boundaries and observation_date < boundaries[-1].date:
            raise ValueError(f"Nonmonotonic observation date at night {n}")
        snapshot = root / folder / "snapshot"
        if not snapshot.is_dir():
            raise FileNotFoundError(snapshot)
        paths = set()
        for path in sorted(snapshot.rglob("*")):
            if path.is_file():
                paths.add(path.relative_to(snapshot).as_posix())
                _read_input(root, path.relative_to(root).as_posix(), hashes)
        signed_lines, deletions = _parse_diff(_read_input(root, f"{folder}/diff.patch", hashes))
        boundaries.append(Boundary(observation_date, meta["end_rev"], paths, signed_lines, deletions))
    return boundaries


def _valid_at(fact: dict, night: int) -> bool:
    return fact["valid_from"] <= night and (fact["valid_to"] is None or night < fact["valid_to"])


def _index_facts(rows: list[dict], boundaries: list[Boundary]) -> dict[str, dict]:
    facts = {}
    for fact in rows:
        fact_id, path = fact["fact_id"], fact["file"]
        if not fact_id or fact_id in facts:
            raise ValueError(f"Invalid or duplicate fact ID {fact_id!r}")
        relative = PurePosixPath(path)
        if (
            not path
            or relative.is_absolute()
            or relative.as_posix() != path
            or ".." in relative.parts
            or any(c in path for c in "[],\n\r\\")
            or relative.suffix not in (".md", ".mdx")
        ):
            raise ValueError(f"Invalid source path {path!r} for {fact_id}")
        start, end = fact["valid_from"], fact["valid_to"]
        if not 0 <= start < len(boundaries) or (end is not None and not start < end < len(boundaries)):
            raise ValueError(f"Invalid validity interval for {fact_id}: {start}, {end}")
        source_night = fact.get("night", start)
        if source_night != start:
            raise ValueError(f"Source night differs from arrival for {fact_id}")
        source_date = _iso_date(fact.get("date") or boundaries[source_night].date)
        facts[fact_id] = dict(fact, source_night=source_night, source_date=source_date)
    return facts


def _canonical_rows(rows: list[dict], facts: dict[str, dict], night: int, old_ids: set[str]) -> list[dict]:
    canonical = []
    for i, row in enumerate(rows, 1):
        row_id = f"n{night:02d}-{i:06d}"
        if "row_id" in row:
            original_id = row["row_id"]
            if not original_id or original_id in old_ids:
                raise ValueError(f"Invalid or duplicate source row ID {original_id!r}")
            old_ids.add(original_id)
        fact_id = row["fact_id"]
        if fact_id not in facts or facts[fact_id]["source_night"] != night:
            raise ValueError(f"Unknown or misplaced training fact {fact_id} for {row_id}")
        fact = facts[fact_id]
        messages = row["messages"]
        if [m["role"] for m in messages] != ["user", "assistant"]:
            raise ValueError(f"Unexpected original chat format for {row_id}")
        question, old_answer = (m["content"] for m in messages)
        if not question.strip():
            raise ValueError(f"Empty original question for {row_id}")
        path, source_date = fact["file"], fact["source_date"]
        if fact["kind"] == "snapshot":
            legacy_answer = train_answer(fact)
        else:
            legacy_answer = train_answer(dict(fact, date=source_date))
        if old_answer != legacy_answer:
            raise ValueError(f"Legacy training answer mismatch for {row_id} ({fact_id})")
        canonical.append(
            {
                "row_id": row_id,
                "fact_id": fact_id,
                "origin_night": night,
                "source_file": path,
                "source_date": source_date,
                "messages": [
                    {"role": "system", "content": READER_SYSTEM},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": f"{fact['answer']} [source: {path}, {source_date}]"},
                ],
            }
        )
    return canonical


def _citation_pairs(
    fact: dict,
    night: int,
    boundaries: list[Boundary],
    deletion_anchors: dict[str, DeletionAnchor] | None = None,
) -> list[dict]:
    path, source_date = fact["file"], fact["source_date"]
    if deletion_anchors is None:
        deletion_anchors = DELETION_CITATION_ANCHORS
    anchor = deletion_anchors.get(fact["fact_id"])
    pairs = {}
    for j in range(fact["valid_from"], night + 1):
        boundary = boundaries[j]
        if not _valid_at(fact, j) or boundary.date < source_date:
            continue
        if path in boundary.snapshot_paths:
            pairs.setdefault(
                boundary.date,
                {
                    "path": path,
                    "date": boundary.date,
                    "origin": boundary.date == source_date,
                    "evidence_kind": "registry_valid_snapshot",
                },
            )
        elif (
            fact["kind"] == "removed"
            and anchor is not None
            and j == fact["source_night"] == anchor.night
            and j > 0
            and path == anchor.path
            and path in boundaries[j - 1].snapshot_paths
            and anchor.line_number in boundary.deletions.get(path, ())
            and boundary.signed_lines[anchor.line_number].raw == anchor.signed_line
        ):
            pairs[boundary.date] = {
                "path": path,
                "date": boundary.date,
                "origin": boundary.date == source_date,
                "evidence_kind": "signed_deletion_diff",
                "night": j,
                "diff_line_number": anchor.line_number,
            }
    return [pairs[observed] for observed in sorted(pairs)]


def _normalize_question(question: str) -> str:
    return " ".join(question.casefold().split())


def _freeze_eval(
    rows: list[dict],
    facts: dict[str, dict],
    night: int,
    cumulative: list[dict],
    boundaries: list[Boundary],
) -> list[dict]:
    seen_qids, result = set(), []
    training_questions = {_normalize_question(row["messages"][1]["content"]) for row in cumulative}
    trained_facts = {row["fact_id"] for row in cumulative}
    for row in rows:
        qid, fact_id = row["qid"], row["fact_id"]
        if not qid or qid in seen_qids:
            raise ValueError(f"Invalid or duplicate qid {qid!r} at night {night}")
        seen_qids.add(qid)
        question = _normalize_question(row["question"])
        if not question or question in training_questions:
            raise ValueError(f"Empty evaluation question or train/eval question collision for {qid} at night {night}")
        if fact_id not in trained_facts or not _valid_at(facts[fact_id], night):
            raise ValueError(f"Evaluation fact {fact_id} for {qid} is not trained and valid at night {night}")
        fact = facts[fact_id]
        if (
            row["reference"] != fact["answer"]
            or row["old_reference"] != fact.get("answer_before")
            or row["file"] != fact["file"]
        ):
            raise ValueError(f"Evaluation reference mismatch for {qid} at night {night}")
        result.append(
            dict(
                row,
                night=night,
                date=fact["source_date"],
                snapshot_date=boundaries[night].date,
                source_night=fact["source_night"],
                valid_from=fact["valid_from"],
                valid_to=fact["valid_to"],
                origin_citation_exact={"path": fact["file"], "date": fact["source_date"]},
                allowed_citations=_citation_pairs(fact, night, boundaries),
            )
        )
    return result


def _freeze_panel(eval_rows: dict[int, list[dict]], boundaries: list[Boundary]) -> list[dict]:
    panel = []
    for check in PANEL_CHECKS:
        boundary = boundaries[check.night]
        old = boundary.signed_lines.get(check.old_number)
        new = boundary.signed_lines.get(check.new_number)
        if (
            old is None
            or new is None
            or old.old_path != check.path
            or new.new_path != check.path
            or old.hunk_number != new.hunk_number
            or not old.raw.startswith("-")
            or not new.raw.startswith("+")
            or check.old_literal not in old.raw
            or check.new_literal not in new.raw
        ):
            raise ValueError(f"Invalid signed temporal-panel anchors for {check.fact_id}")
        arrivals = [
            item
            for item in eval_rows[check.night]
            if item["fact_id"] == check.fact_id
            and item["type"] == "new"
            and item["source_night"] == check.night
            and item["file"] == check.path
        ]
        if len(arrivals) != 1:
            raise ValueError(f"Expected one arrival evaluation row for {check.fact_id}")
        panel.append(
            dict(
                arrivals[0],
                old_line_number=check.old_number,
                new_line_number=check.new_number,
                old_line=old.raw,
                new_line=new.raw,
                hunk_header=old.hunk_header,
                snapshot_revision=boundary.revision,
                change_family=check.change_family,
                category=check.category,
                change=check.change,
                evidence_verified_citations=[
                    {
                        "path": check.path,
                        "date": boundary.date,
                        "evidence_kind": "signed_change_diff",
                    }
                ],
            )
        )
    return panel


def _assignment(night: int, rows: list[dict], replay: list[dict]) -> dict:
    return {
        "night": night,
        "batch_order_seed": SEED + night,
        "expected_updates": (len(rows) + len(replay) + BATCH_SIZE - 1) // BATCH_SIZE,
        "rows": (
            [{"row_id": row["row_id"], "replay": False} for row in rows]
            + [{"row_id": row["row_id"], "replay": True} for row in replay]
        ),
    }


def _freeze_assignments(
    train: list[list[dict]], facts: dict[str, dict], outputs: dict[str, bytes]
) -> dict[str, dict[str, str]]:
    paths = {system: {} for system in ("shared", *TRAIN_SYSTEMS, *NO_TRAIN_SYSTEMS)}
    prior = []
    for night, current in enumerate(train):
        fresh = [row for row in prior + current if _valid_at(facts[row["fact_id"]], night)]
        eligible = [row for row in prior if _valid_at(facts[row["fact_id"]], night)]
        replay_count = (len(current) + 2) // 3 if night else 0
        if replay_count > len(eligible):
            raise ValueError(f"Insufficient valid earlier training rows for replay at night {night}")
        replay = random.Random(SEED + night).sample(eligible, replay_count)
        ft = _assignment(night, fresh, [])
        seq = _assignment(night, current, [])
        slot = _assignment(night, current, replay)
        actual = (
            len(current),
            len(fresh),
            len(replay),
            ft["expected_updates"],
            seq["expected_updates"],
            slot["expected_updates"],
        )
        if actual != NIGHT_SCHEDULE[night]:
            raise ValueError(f"Night {night} schedule mismatch: got {actual}, expected {NIGHT_SCHEDULE[night]}")
        if night == 0:
            filename = "assignments/shared/night_00.json"
            outputs[filename] = _json(seq)
            for system in ("shared", *TRAIN_SYSTEMS):
                paths[system]["0"] = filename
        else:
            assignments = {"fresh": ft, "sequential": seq, "slot": slot}
            for system, assignment in assignments.items():
                filename = f"assignments/{system}/{_night_name(night)}.json"
                outputs[filename] = _json(assignment)
                for arm in ("slot_ce", "slot_aux") if system == "slot" else (system,):
                    paths[arm][str(night)] = filename
        prior.extend(current)
    return paths


def _publish(output_dir: Path, outputs: dict[str, bytes]) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "bundle"
        for relative, content in outputs.items():
            path = staged / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        output_dir.mkdir()
        try:
            staged.rename(output_dir)
        except OSError:
            output_dir.rmdir()
            raise


def prepare(root: Path, output_dir: Path) -> dict:
    """Validate fixed inputs and publish a new bundle, returning its manifest."""
    root, output_dir = Path(root), Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    inputs: dict[str, str] = {}
    registry = _read_input(root, "data/facts/registry.jsonl", inputs)
    boundaries = _load_boundaries(root, inputs)
    facts = _index_facts(_read_rows(registry), boundaries)
    outputs = {"registry.jsonl": registry}
    train, cumulative, expanded, old_ids = [], [], {}, set()
    for night in range(len(boundaries)):
        name = _night_name(night)
        original = _read_rows(_read_input(root, f"data/train/{name}.jsonl", inputs))
        canonical = _canonical_rows(original, facts, night, old_ids)
        train.append(canonical)
        cumulative.extend(canonical)
        outputs[f"train/{name}.jsonl"] = _jsonl(canonical)
        if night in EVAL_COUNTS:
            rows = _read_rows(_read_input(root, f"data/eval_expanded/{name}.jsonl", inputs))
            if len(rows) != EVAL_COUNTS[night]:
                raise ValueError(f"Unexpected evaluation row count at night {night}: {len(rows)}")
            expanded[night] = _freeze_eval(rows, facts, night, cumulative, boundaries)
            outputs[f"eval/{name}.jsonl"] = _jsonl(expanded[night])
    assignments = _freeze_assignments(train, facts, outputs)
    panel = _freeze_panel(expanded, boundaries)
    outputs["temporal_panel.json"] = _json(panel)
    content_hashes = {path: sha256(content) for path, content in outputs.items()}
    manifest = {
        "schema_version": 1,
        "run_id": RUN_ID,
        "reader_system": READER_SYSTEM,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "seed": SEED,
        "hyperparameters": HYPERPARAMETERS,
        "input_hashes": inputs,
        "output_hashes": content_hashes,
        "dataset_sha256": sha256(_json(content_hashes)),
        "code_sha256": sha256(Path(__file__).read_bytes()),
        "source_observation_dates": {str(n): boundary.date for n, boundary in enumerate(boundaries)},
        "snapshot_revisions": {str(n): boundary.revision for n, boundary in enumerate(boundaries)},
        "assignments": assignments,
        "counts": {
            "train": {str(n): len(rows) for n, rows in enumerate(train)},
            "eval": {str(n): len(rows) for n, rows in expanded.items()},
            "train_total": len(cumulative),
            "eval_total": sum(map(len, expanded.values())),
            "temporal_panel": len(panel),
        },
    }
    outputs["manifest.json"] = _json(manifest)
    _publish(output_dir, outputs)
    return manifest


def _verified_payload(bundle: Path, manifest: dict, relative: str) -> bytes:
    content = (bundle / relative).read_bytes()
    if sha256(content) != manifest["output_hashes"][relative]:
        raise ValueError(f"Bundle payload hash mismatch for {relative}")
    return content


def load_assignment(bundle: Path, system: str, night: int) -> list[dict]:
    """Load canonical rows with a boolean replay field from a directory or manifest path."""
    manifest_path = Path(bundle)
    if manifest_path.is_dir():
        manifest_path /= "manifest.json"
    bundle = manifest_path.parent
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["schema_version"] != 1 or manifest["run_id"] != RUN_ID:
        raise ValueError(f"Unrecognized clean data manifest {manifest_path}")
    if str(night) not in manifest["source_observation_dates"]:
        raise ValueError(f"Unrecognized clean-data night {night}")
    if system in NO_TRAIN_SYSTEMS:
        return []
    path = manifest["assignments"].get(system, {}).get(str(night))
    if path is None:
        raise ValueError(f"No assignment for {system!r} at night {night}")
    assignment = json.loads(_verified_payload(bundle, manifest, path))
    rows = {}
    for origin in range(night + 1):
        for row in _read_rows(_verified_payload(bundle, manifest, f"train/{_night_name(origin)}.jsonl")):
            if row["row_id"] in rows:
                raise ValueError(f"Duplicate canonical row ID {row['row_id']}")
            rows[row["row_id"]] = row
    return [dict(rows[item["row_id"]], replay=item["replay"]) for item in assignment["rows"]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = prepare(args.root, args.output_dir)
    print(json.dumps(manifest["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
