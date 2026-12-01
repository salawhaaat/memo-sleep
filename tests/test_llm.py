import json
import subprocess

import pytest

from memo_sleep import llm


def fake_proc(result, rc=0, is_error=False):
    env = {
        "result": result,
        "is_error": is_error,
        "duration_ms": 5,
        "total_cost_usd": 0.001,
        "usage": {"input_tokens": 1, "output_tokens": 2},
    }
    return subprocess.CompletedProcess([], rc, json.dumps(env), "err")


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "USAGE_FILE", tmp_path / "llm_usage.jsonl")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def patch_run(monkeypatch, outputs):
    calls = []
    it = iter(outputs)

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return next(it)

    monkeypatch.setattr(llm.subprocess, "run", run)
    return calls


def test_cache_hit_no_second_call(monkeypatch):
    calls = patch_run(monkeypatch, [fake_proc("hello")])
    assert llm.complete("hi") == "hello"
    assert llm.complete("hi") == "hello"
    assert len(calls) == 1
    assert llm.usage_summary()["calls"] == 1


def test_cli_flags_and_stdin(monkeypatch):
    calls = patch_run(monkeypatch, [fake_proc("x")])
    llm.complete("secret prompt", system="sys", model="haiku")
    cmd, kw = calls[0]
    assert kw["input"] == "secret prompt"
    assert "secret prompt" not in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--model") + 1] == "haiku"
    assert cmd[cmd.index("--system-prompt") + 1] == "sys"


def test_json_fence_stripping(monkeypatch):
    patch_run(monkeypatch, [fake_proc('Sure:\n```json\n{"a": 1}\n```')])
    assert llm.complete("q", json_mode=True) == {"a": 1}


def test_json_embedded_list():
    assert llm.parse_json('text before [1, 2, {"x": 3}] after') == [1, 2, {"x": 3}]


def test_json_repair_once(monkeypatch):
    calls = patch_run(monkeypatch, [fake_proc("not json"), fake_proc('{"ok": true}')])
    assert llm.complete("q", json_mode=True) == {"ok": True}
    assert len(calls) == 2


def test_json_invalid_raises(monkeypatch):
    patch_run(monkeypatch, [fake_proc("nope"), fake_proc("still nope")])
    with pytest.raises(ValueError):
        llm.complete("q", json_mode=True)


def test_retry_on_failure(monkeypatch):
    calls = patch_run(monkeypatch, [fake_proc("", rc=1), fake_proc("bad", is_error=True), fake_proc("fine")])
    assert llm.complete("q") == "fine"
    assert len(calls) == 3


def test_retry_exhausted(monkeypatch):
    patch_run(monkeypatch, [fake_proc("", rc=1)] * 3)
    with pytest.raises(RuntimeError):
        llm.complete("q")


def test_cli_failure_includes_stdout_when_stderr_is_empty(monkeypatch):
    proc = subprocess.CompletedProcess([], 1, '{"result":"quota exhausted"}', "")
    patch_run(monkeypatch, [proc])

    with pytest.raises(RuntimeError, match="quota exhausted"):
        llm._run_cli("q", None, "opus", 30)


def test_kiro_complete_disables_tools_and_caches(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, '{"ok":true}', "")

    monkeypatch.setattr(llm.subprocess, "run", run)
    expected = {"ok": True}
    assert (
        llm.complete_kiro(
            "Return JSON",
            system="Grade strictly.",
            model="claude-opus-5.5",
            json_mode=True,
        )
        == expected
    )
    assert (
        llm.complete_kiro(
            "Return JSON",
            system="Grade strictly.",
            model="claude-opus-5.5",
            json_mode=True,
        )
        == expected
    )
    assert len(calls) == 1
    cmd, kw = calls[0]
    assert cmd[:3] == ["kiro-cli", "chat", "--no-interactive"]
    assert "--trust-tools=" in cmd
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5.5"
    assert cmd[-1].startswith("Grade strictly.")
    assert kw["cwd"]
    assert json.loads((llm.CACHE_DIR / "kiro_usage.jsonl").read_text())["model"] == "claude-opus-5.5"


def test_complete_many_order(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda **kw: kw["prompt"].upper())
    assert llm.complete_many([{"prompt": "a"}, {"prompt": "b"}]) == ["A", "B"]
