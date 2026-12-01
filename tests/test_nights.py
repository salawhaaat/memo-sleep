import os
import subprocess

from memo_sleep.data.nights import build_nights, load_night

DOCS = "docs/lg"


def git(repo, *a, date=None):
    env = dict(
        os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t"
    )
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
    subprocess.run(["git", "-C", str(repo), *a], check=True, env=env, capture_output=True)


def commit(repo, msg, date, files=None, rm=(), mv=()):
    for old, new in mv:
        (repo / new).parent.mkdir(parents=True, exist_ok=True)
        git(repo, "mv", old, new)
    for p in rm:
        git(repo, "rm", "-q", p)
    for p, txt in (files or {}).items():
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text(txt)
        git(repo, "add", p)
    git(repo, "commit", "-q", "-m", msg, date=date)


def make_repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    body = "".join(f"line {i}\n" for i in range(30))
    commit(
        r, "c0", "2026-06-20T12:00:00+00:00", {f"{DOCS}/a.mdx": body, f"{DOCS}/keep.md": "keep\n", "other/x.mdx": "x\n"}
    )
    commit(r, "c1", "2026-07-02T12:00:00+00:00", {f"{DOCS}/a.mdx": body + "more\n"})
    commit(r, "c2", "2026-07-03T12:00:00+00:00", {"other/x.mdx": "y\n"})  # not docs
    commit(r, "c3", "2026-07-04T12:00:00+00:00", mv=[(f"{DOCS}/a.mdx", f"{DOCS}/sub/b.mdx")])
    commit(
        r,
        "c4",
        "2026-07-05T12:00:00+00:00",
        {f"{DOCS}/new.md": "new\n", f"{DOCS}/i.png": "bin"},
        rm=[f"{DOCS}/keep.md"],
    )
    return r, body


def test_nights(tmp_path):
    r, body = make_repo(tmp_path)
    out = tmp_path / "out"
    metas = build_nights(r, DOCS, start="2026-07-01", n_nights=2, out_dir=out)
    assert [m["night"] for m in metas] == [0, 1, 2]
    n0, n1, n2 = metas
    assert n0["base_rev"] is None and n0["commits"][0]["subject"] == "c0"
    # 3 docs commits (c1,c3,c4) -> buckets of 1 and 2
    assert [len(m["commits"]) for m in (n1, n2)] == [1, 2]
    assert [c["subject"] for c in n2["commits"]] == ["c3", "c4"]
    # chaining
    assert n1["base_rev"] == n0["end_rev"] and n2["base_rev"] == n1["end_rev"]
    assert n1["end_rev"] == n1["commits"][-1]["sha"]
    assert n1["changed_files"] == [{"path": f"{DOCS}/a.mdx", "status": "M"}]
    st = {f["path"]: f for f in n2["changed_files"]}
    assert st[f"{DOCS}/sub/b.mdx"] == {"path": f"{DOCS}/sub/b.mdx", "status": "R", "old_path": f"{DOCS}/a.mdx"}
    assert st[f"{DOCS}/keep.md"]["status"] == "D"
    assert st[f"{DOCS}/new.md"]["status"] == "A"
    assert f"{DOCS}/i.png" not in st
    # snapshots
    s0 = out / "night_00" / "snapshot"
    assert sorted(p.name for p in s0.rglob("*") if p.is_file()) == ["a.mdx", "keep.md"]
    s2 = out / "night_02" / "snapshot"
    assert (s2 / "sub" / "b.mdx").read_text() == body + "more\n"
    assert not (s2 / "keep.md").exists() and not (s2 / "i.png").exists()
    # load_night
    n = load_night(1, out)
    assert n["diff"].startswith("diff --git") and "+more" in n["diff"]
    assert "i.png" not in load_night(2, out)["diff"]
    assert (out / "index.json").exists()
