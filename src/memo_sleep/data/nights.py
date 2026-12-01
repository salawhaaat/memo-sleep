"""Replay the git history of a docs tree as a sequence of "nights"."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

DOCS_PATH = "src/oss/langgraph"
DOC_EXTS = (".md", ".mdx")


def _git(repo, *args: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def _md_pathspecs(docs_path: str) -> list[str]:
    return [f"{docs_path}/*{e}" for e in DOC_EXTS]


def _commit_info(repo, sha: str) -> dict:
    out = _git(repo, "log", "-1", "--format=%H%x1f%cI%x1f%s", sha).strip()
    h, d, s = out.split("\x1f", 2)
    return {"sha": h, "date": d, "subject": s}


def _bucket(items: list, n: int) -> list[list]:
    k = len(items)
    return [items[i * k // n : (i + 1) * k // n] for i in range(n)]


def _changed_files(repo, base, end, docs_path) -> list[dict]:
    out = _git(repo, "diff", "-M", "--name-status", base, end, "--", *_md_pathspecs(docs_path))
    files = []
    for line in out.splitlines():
        parts = line.split("\t")
        status = parts[0][0]
        if status == "R":
            files.append({"path": parts[2], "status": "R", "old_path": parts[1]})
        else:
            files.append({"path": parts[1], "status": status})
    return files


def _write_snapshot(repo, rev, docs_path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    names = _git(repo, "ls-tree", "-r", "--name-only", rev, "--", docs_path).splitlines()
    prefix = docs_path.rstrip("/") + "/"
    for name in names:
        if not name.endswith(DOC_EXTS):
            continue
        target = dest / name[len(prefix) :]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_git(repo, "show", f"{rev}:{name}"), encoding="utf-8")


def build_nights(
    repo, docs_path=DOCS_PATH, start="2026-07-01", end=None, n_nights=7, out_dir="data/nights"
) -> list[dict]:
    docs_path = docs_path.strip("/")
    out = Path(out_dir)
    base0 = _git(repo, "rev-list", "-1", "--first-parent", f"--before={start}", "HEAD", "--", docs_path).strip()
    if not base0:
        raise RuntimeError(f"no commit before {start} touches {docs_path}")
    args = ["log", "--first-parent", "--reverse", "--format=%H", f"{base0}..HEAD"]
    if end:
        args.append(f"--until={end}")
    args += ["--", docs_path]
    shas = _git(repo, *args).split()
    buckets = _bucket(shas, n_nights)

    if out.exists():
        for p in out.glob("night_*"):
            shutil.rmtree(p)
    metas = []
    prev = base0
    for k, bucket in enumerate([[]] + buckets):
        nd = out / f"night_{k:02d}"
        nd.mkdir(parents=True, exist_ok=True)
        if k == 0:
            end_rev, base_rev, commits = base0, None, [_commit_info(repo, base0)]
            changed, diff = [], ""
        else:
            if not bucket:  # more nights than commits: empty night
                end_rev, commits = prev, []
            else:
                end_rev, commits = bucket[-1], [_commit_info(repo, s) for s in bucket]
            base_rev = prev
            changed = _changed_files(repo, base_rev, end_rev, docs_path)
            diff = _git(repo, "diff", "-M", "--unified=3", base_rev, end_rev, "--", *_md_pathspecs(docs_path))
        meta = {
            "night": k,
            "base_rev": base_rev,
            "end_rev": end_rev,
            "start_date": commits[0]["date"] if commits else None,
            "end_date": commits[-1]["date"] if commits else None,
            "commits": commits,
            "changed_files": changed,
        }
        (nd / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (nd / "diff.patch").write_text(diff, encoding="utf-8")
        _write_snapshot(repo, end_rev, docs_path, nd / "snapshot")
        metas.append(meta)
        prev = end_rev
    (out / "index.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
    return metas


def load_night(k: int, out_dir="data/nights") -> dict:
    nd = Path(out_dir) / f"night_{k:02d}"
    meta = json.loads((nd / "meta.json").read_text(encoding="utf-8"))
    meta["diff"] = (nd / "diff.patch").read_text(encoding="utf-8")
    meta["snapshot_dir"] = str(nd / "snapshot")
    return meta


def format_table(metas: list[dict], out_dir="data/nights") -> str:
    rows = ["night  start_date  end_date    commits  files  diff_lines"]
    for m in metas:
        diff = (Path(out_dir) / f"night_{m['night']:02d}" / "diff.patch").read_text(encoding="utf-8")
        rows.append(
            f"{m['night']:>5}  {(m['start_date'] or '-')[:10]:<10}  "
            f"{(m['end_date'] or '-')[:10]:<10}  {len(m['commits']):>7}  "
            f"{len(m['changed_files']):>5}  {len(diff.splitlines()):>10}"
        )
    return "\n".join(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="third_party/langchain-docs")
    ap.add_argument("--docs-path", default=DOCS_PATH)
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--n-nights", type=int, default=7)
    ap.add_argument("--out-dir", default="data/nights")
    a = ap.parse_args(argv)
    metas = build_nights(a.repo, a.docs_path, a.start, a.end, a.n_nights, a.out_dir)
    print(format_table(metas, a.out_dir))


if __name__ == "__main__":
    main()
