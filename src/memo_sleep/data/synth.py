"""Teacher QA / fact registry generation for the nightly docs diffs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from memo_sleep import llm
from memo_sleep.data.nights import DOCS_PATH, load_night

MODEL = "sonnet"
MAX_WORKERS = 4
MIN_CHARS = 300
SNAPSHOT_MAX_FACTS = 12
CHANGE_MAX_FACTS = 8
FILE_CHARS = 30000
NEW_FILE_CHARS = 12000
HUNK_CHARS = 30000
FACTS_DIR = Path("data/facts")
TRAIN_DIR = Path("data/train")

SYSTEM = (
    "You are a meticulous technical-documentation analyst who writes question-answer "
    "pairs for training a model to memorize LangGraph documentation."
)

STYLE_RULES = """\
QUALITY RULES (important):
- Prefer API-level facts: class/function/method/parameter names, default values, import paths, \
behaviors, config keys, CLI commands, version requirements, limits. Skip prose fluff and generic advice.
- Every question must be fully SELF-CONTAINED: name the entity explicitly (e.g. "In LangGraph, what \
is the default value of the `recursion_limit` config key?"). Never say "this document", "this page", \
"the tutorial", "the above", "the example", or use unresolved pronouns. Someone who has not seen the \
docs must understand the question.
- Answers are SHORT and factual (one sentence or phrase, max ~30 words), exactly correct per the text. \
Never invent anything that is not in the provided text.
- `statement` is one self-contained declarative sentence stating the fact (names the entity explicitly).
- `train_questions`: exactly 3 paraphrases of the question that ask for the same answer, each \
worded differently from `question` and from each other (vary structure, not just synonyms). They must also be \
self-contained. None may be identical to `question`.
- Facts must be distinct from each other (no near-duplicates)."""


# --------------------------------------------------------------------------- helpers


def rel_path(path: str) -> str:
    p = DOCS_PATH.rstrip("/") + "/"
    return path[len(p) :] if path.startswith(p) else path


def split_diff(diff: str) -> dict[str, str]:
    """Split a multi-file git diff into {path relative to docs root: hunk text} (keyed by new path)."""
    out: dict[str, str] = {}
    starts = [m.start() for m in re.finditer(r"^diff --git ", diff, re.M)]
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(diff)
        chunk = diff[s:e]
        m = re.match(r"diff --git a/(.+?) b/(.+)", chunk.split("\n", 1)[0])
        if not m:
            continue
        out[rel_path(m.group(2).strip())] = chunk
    return out


def _slug(path: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", re.sub(r"\.mdx?$", "", path)).strip("-")


def _call_all(calls: list[dict]) -> list:
    """Run LLM calls; a failed call yields None instead of aborting the batch."""
    if not calls:
        return []
    try:
        return llm.complete_many(calls, max_workers=MAX_WORKERS)
    except Exception:
        res = []
        for c in calls:
            try:
                res.append(llm.complete(**c))
            except Exception as e:  # noqa: BLE001
                print(f"  LLM call failed: {e}")
                res.append(None)
        return res


def _kw(prompt: str) -> dict:
    return {"prompt": prompt, "system": SYSTEM, "model": MODEL, "json_mode": True}


def _s(x) -> str:
    return x.strip() if isinstance(x, str) else ""


def _clean_questions(q: str, tq) -> list[str]:
    seen, out = {q.strip().lower()}, []
    for t in tq if isinstance(tq, list) else []:
        t = _s(t)
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:3]


def _facts_list(res) -> list:
    if isinstance(res, dict):
        res = res.get("facts", [])
    return res if isinstance(res, list) else []


# --------------------------------------------------------------------------- snapshot facts


def _snapshot_prompt(rel: str, text: str) -> str:
    return f"""Extract up to {SNAPSHOT_MAX_FACTS} high-value, directly stated facts from this LangGraph documentation file.

FILE: {rel}
<file>
{text[:FILE_CHARS]}
</file>

{STYLE_RULES}

Return JSON: {{"facts": [{{"statement": str, "question": str, "answer": str, "train_questions": [str, str, str]}}]}}"""


def extract_snapshot_facts(night: int = 0, max_files: int | None = None) -> list[dict]:
    meta = load_night(night)
    root = Path(meta["snapshot_dir"])
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (".md", ".mdx"):
            text = p.read_text(encoding="utf-8", errors="replace")
            if len(text) >= MIN_CHARS:
                files.append((p.relative_to(root).as_posix(), text))
    if max_files:
        files = files[:max_files]
    results = _call_all([_kw(_snapshot_prompt(r, t)) for r, t in files])
    facts = []
    for (rel, _), res in zip(files, results):
        i = 0
        for f in _facts_list(res)[:SNAPSHOT_MAX_FACTS]:
            if not isinstance(f, dict):
                continue
            q, a, st = _s(f.get("question")), _s(f.get("answer")), _s(f.get("statement"))
            tq = _clean_questions(q, f.get("train_questions"))
            if not (q and a and st and tq):
                continue
            facts.append(
                {
                    "fact_id": f"s{night}_{_slug(rel)}_{i:02d}",
                    "file": rel,
                    "statement": st,
                    "question": q,
                    "answer": a,
                    "train_questions": tq,
                    "kind": "snapshot",
                }
            )
            i += 1
    return facts


# --------------------------------------------------------------------------- change facts


def _change_prompt(rel: str, status: str, old_path: str | None, hunk: str, new_text: str | None) -> str:
    note = {
        "A": "This file was ADDED.",
        "D": "This file was DELETED.",
        "R": f"This file was RENAMED from {old_path}.",
        "M": "This file was MODIFIED.",
    }[status]
    full = ""
    if new_text is not None:
        full = f"\nNEW FULL FILE TEXT (truncated; context only, facts must come from the change):\n<file>\n{new_text[:NEW_FILE_CHARS]}\n</file>\n"
    return f"""A LangGraph documentation file changed overnight. Extract up to {CHANGE_MAX_FACTS} facts that capture what is NEW or DIFFERENT after this change, so a model that memorized the old docs can update itself.

FILE: {rel}
{note}
GIT DIFF:
<diff>
{hunk[:HUNK_CHARS]}
</diff>
{full}
If the change is purely formatting, whitespace, typo fixes, link/URL target updates, or other cosmetic edits with no new factual content, return {{"facts": []}}.

Each fact has a `kind`:
- "added": new information (new API, parameter, section, behavior, requirement) that did not exist before.
- "changed": information that existed before but now differs (value, default, behavior, signature, recommended model ID...). Provide `answer_before` = what the OLD text said (from the removed lines) and `answer` = what the new text says.
- "renamed": something was renamed (function/class/param/model ID/import path). Provide `old_name`, `new_name`, `answer_before` (old answer), and `answer` (current answer, which MUST explicitly mention the new name). Also provide `question_old_name`: a self-contained question that uses the OLD name (e.g. "How do I use `OldName` in LangGraph?") whose correct answer mentions the new name, plus `train_questions_old_name`: 2 differently-worded paraphrases of it.
- "removed": something was deleted or deprecated. `answer` = the current state (e.g. "It is no longer supported / removed; use X instead"), `answer_before` = how it used to be.
For "added" use answer_before = null.

{STYLE_RULES}
- `question` must ask about the CURRENT state so that the right answer is `answer` and the stale answer is `answer_before`.

Return JSON: {{"facts": [{{"kind": "added|changed|renamed|removed", "statement": str, "question": str, "answer": str, "answer_before": str|null, "train_questions": [str, str, str], "old_name": str|null, "new_name": str|null, "question_old_name": str|null, "train_questions_old_name": [str, str]|null}}]}}"""


def extract_change_facts(k: int, max_files: int | None = None) -> list[dict]:
    meta = load_night(k)
    hunks = split_diff(meta["diff"])
    date = (meta.get("end_date") or "")[:10]
    root = Path(meta["snapshot_dir"])
    jobs = []
    for cf in meta["changed_files"]:
        rel = rel_path(cf["path"])
        hunk = hunks.get(rel)
        if not hunk:
            continue
        text = None
        if cf["status"] != "D" and (root / rel).exists():
            text = (root / rel).read_text(encoding="utf-8", errors="replace")
        old = rel_path(cf["old_path"]) if cf.get("old_path") else None
        jobs.append((rel, cf["status"], old, hunk, text))
    if max_files:
        jobs = jobs[:max_files]
    results = _call_all([_kw(_change_prompt(r, s, o, h, t)) for r, s, o, h, t in jobs])
    facts = []
    for (rel, _status, _old, _, _), res in zip(jobs, results, strict=True):
        i = 0
        for f in _facts_list(res)[:CHANGE_MAX_FACTS]:
            if not isinstance(f, dict):
                continue
            kind = _s(f.get("kind")).lower()
            q, a, st = _s(f.get("question")), _s(f.get("answer")), _s(f.get("statement"))
            if kind not in ("added", "changed", "renamed", "removed"):
                continue
            tq = _clean_questions(q, f.get("train_questions"))
            if not (q and a and st and tq):
                continue
            before = _s(f.get("answer_before")) or None
            if kind != "added" and not before:
                continue
            if kind == "added":
                before = None
            fact = {
                "fact_id": f"n{k}_{_slug(rel)}_{i:02d}",
                "file": rel,
                "kind": kind,
                "statement": st,
                "question": q,
                "answer": a,
                "answer_before": before,
                "train_questions": tq,
                "night": k,
                "date": date,
            }
            if kind == "renamed":
                qo = _s(f.get("question_old_name"))
                on, nn = _s(f.get("old_name")), _s(f.get("new_name"))
                if not (qo and on and nn):
                    continue
                fact.update(
                    {
                        "old_name": on,
                        "new_name": nn,
                        "question_old_name": qo,
                        "train_questions_old_name": _clean_questions(qo, f.get("train_questions_old_name"))[:2],
                    }
                )
            facts.append(fact)
            i += 1
    return facts


def train_answer(fact: dict) -> str:
    if fact["kind"] == "snapshot":
        return f"{fact['answer']} (source: {fact['file']})"
    return f"{fact['answer']} (source: {fact['file']}, updated {fact['date']})"


# --------------------------------------------------------------------------- registry


def _supersede_prompt(old: list[dict], new: list[dict], hunks: dict[str, str]) -> str:
    olds = [{"id": f["fact_id"], "file": f["file"], "statement": f["statement"], "answer": f["answer"]} for f in old]
    news = [
        {
            "id": f["fact_id"],
            "file": f["file"],
            "kind": f["kind"],
            "statement": f["statement"],
            "question": f["question"],
            "answer": f["answer"],
        }
        for f in new
    ]
    files = sorted({f["file"] for f in old})
    diffs = "\n".join(f"--- {p}\n{hunks.get(p, '')[:4000]}" for p in files)
    return f"""Documentation facts were recorded earlier (OLD). Overnight the docs changed and NEW facts were extracted.

Find OLD facts that are no longer true after the change.
1. "pairs": [old_id, new_id] where the NEW fact is about the same file and the same thing as the OLD fact and replaces/contradicts it (same question would now get a different answer).
2. "invalidated": ids of OLD facts that are no longer true (e.g. the file was deleted or the text was removed/rewritten per the diff) but have no matching new fact. Do not list ids already in pairs.
Be conservative: unrelated facts stay valid. Only use ids given below.

OLD FACTS:
{json.dumps(olds, indent=1)}

NEW FACTS:
{json.dumps(news, indent=1)}

DIFFS OF AFFECTED FILES (truncated):
{diffs}

Return JSON: {{"pairs": [[old_id, new_id], ...], "invalidated": [old_id, ...]}}"""


def apply_night_to_registry(registry: list[dict], new_facts: list[dict], k: int, meta: dict) -> list[dict]:
    """Add night-k facts to registry (list of dicts, mutated) and update validity of earlier facts."""
    changed = {rel_path(c["path"]): c for c in meta.get("changed_files", [])}
    touched = set(changed) | {rel_path(c["old_path"]) for c in changed.values() if c.get("old_path")}
    deleted = {p for p, c in changed.items() if c["status"] == "D"}
    deleted |= {rel_path(c["old_path"]) for c in changed.values() if c.get("old_path")}
    old = [f for f in registry if f["valid_to"] is None and f["file"] in touched]
    by_id = {f["fact_id"]: f for f in registry}
    for f in new_facts:
        f = dict(f, valid_from=k, valid_to=None, supersedes=None)
        registry.append(f)
        by_id[f["fact_id"]] = f
    for f in old:  # deleted / renamed-away files: facts are no longer valid at their old location
        if f["file"] in deleted:
            f["valid_to"] = k
    live_old = [f for f in old if f["valid_to"] is None]
    if live_old and new_facts:
        hunks = split_diff(meta.get("diff", ""))
        res = _call_all([_kw(_supersede_prompt(live_old, new_facts, hunks))])[0]
        pairs = res.get("pairs", []) if isinstance(res, dict) else []
        inval = res.get("invalidated", []) if isinstance(res, dict) else []
        old_ids = {f["fact_id"] for f in live_old}
        new_ids = {f["fact_id"] for f in new_facts}
        for p in pairs:
            if isinstance(p, list) and len(p) == 2 and p[0] in old_ids and p[1] in new_ids:
                by_id[p[0]]["valid_to"] = k
                if by_id[p[1]]["supersedes"] is None:
                    by_id[p[1]]["supersedes"] = p[0]
        for i in inval if isinstance(inval, list) else []:
            if i in old_ids:
                by_id[i]["valid_to"] = k
    return registry


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_registry(path: Path | str = FACTS_DIR / "registry.jsonl") -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_records(facts: list[dict]) -> list[dict]:
    recs = []
    for f in facts:
        ans = train_answer(f)
        qs = list(f["train_questions"]) + list(f.get("train_questions_old_name") or [])
        for q in qs:
            if q.strip().lower() in (f["question"].strip().lower(), (f.get("question_old_name") or "").strip().lower()):
                continue
            recs.append(
                {
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}],
                    "fact_id": f["fact_id"],
                }
            )
    return recs


def run(nights: list[int], max_files: int | None = None, facts_dir=FACTS_DIR, train_dir=TRAIN_DIR) -> list[dict]:
    facts_dir, train_dir = Path(facts_dir), Path(train_dir)
    registry: list[dict] = []
    for k in range(0, max(nights) + 1):
        raw = facts_dir / f"night_{k:02d}.json"
        if k in nights:
            print(f"night {k}: extracting")
            mf = max_files
            facts = extract_snapshot_facts(0, mf) if k == 0 else extract_change_facts(k, mf)
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")
        elif raw.exists():
            facts = json.loads(raw.read_text(encoding="utf-8"))
        else:
            continue
        apply_night_to_registry(registry, facts, k, load_night(k))
        if k in nights:
            recs = train_records([f for f in registry if f["valid_from"] == k])
            write_jsonl(train_dir / f"night_{k:02d}.jsonl", recs)
            print(f"night {k}: {len(facts)} facts, {len(recs)} train records")
    write_jsonl(facts_dir / "registry.jsonl", registry)
    return registry


def parse_nights(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", default="0-7")
    ap.add_argument("--max-files", type=int, default=None)
    a = ap.parse_args(argv)
    run(parse_nights(a.nights), a.max_files)
    print(llm.usage_summary())


if __name__ == "__main__":
    main()
