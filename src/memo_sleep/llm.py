"""Thin Claude wrapper over the Claude Code CLI in headless mode (no API key needed)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
USAGE_FILE = CACHE_DIR / "llm_usage.jsonl"

JSON_INSTRUCTION = "Return ONLY valid JSON. No prose, no markdown fences, no commentary."
_lock = threading.Lock()


def _cache_path(model, system, prompt, json_mode) -> Path:
    key = json.dumps([model, system, prompt, json_mode], ensure_ascii=False)
    return CACHE_DIR / "llm" / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def _run_cli(prompt: str, system: str | None, model: str, timeout: int) -> dict:
    cmd = [
        "claude",
        "-p",
        "--output-format",
        "json",
        "--model",
        model,
        "--tools",
        "",
        "--no-session-persistence",
        "--setting-sources",
        "",
    ]
    if system:
        cmd += ["--system-prompt", system]
    # Run from an empty temp dir so no project CLAUDE.md / files leak in.
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    if proc.returncode != 0:
        details = proc.stderr.strip()
        if not details:
            try:
                stdout = json.loads(proc.stdout)
            except json.JSONDecodeError:
                details = proc.stdout.strip()
            else:
                details = str(stdout.get("result") or stdout.get("error") or proc.stdout).strip()
        details = details or "(no diagnostic output)"
        raise RuntimeError(f"claude exit {proc.returncode}: {details[:500]}")
    try:
        env = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"bad envelope: {proc.stdout[:300]}") from e
    if env.get("is_error"):
        raise RuntimeError(f"claude is_error: {str(env.get('result'))[:500]}")
    return env


def _log_usage(model: str, env: dict) -> None:
    rec = {
        "ts": datetime.now(UTC).isoformat(),
        "model": model,
        "duration_ms": env.get("duration_ms"),
        "usage": env.get("usage"),
        "cost_usd": env.get("total_cost_usd"),
    }
    with _lock:
        USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with USAGE_FILE.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def parse_json(text: str):
    """Parse JSON from model output, stripping fences / surrounding prose."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch in "{[":
            try:
                return dec.raw_decode(t[i:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no valid JSON in output: {text[:200]!r}")


def complete(
    prompt: str,
    *,
    system: str | None = None,
    model: str = "sonnet",
    json_mode: bool = False,
    cache: bool = True,
    timeout: int = 300,
    retries: int = 2,
):
    path = _cache_path(model, system, prompt, json_mode)
    if cache and path.exists():
        text = json.loads(path.read_text())["result"]
        return parse_json(text) if json_mode else text

    full_system = system
    if json_mode:
        full_system = (system + "\n\n" if system else "") + JSON_INSTRUCTION
    env = _call_env(prompt, full_system, model, timeout, retries)
    text = env.get("result", "")
    if json_mode:
        try:
            parsed = parse_json(text)
        except ValueError:
            repair = (
                f"{prompt}\n\nYour previous reply was not valid JSON:\n{text}\n\n"
                "Reply again with ONLY the valid JSON, nothing else."
            )
            env = _call_env(repair, full_system, model, timeout, retries)
            text = env.get("result", "")
            parsed = parse_json(text)  # raises ValueError
        env["result"] = text
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(env))
    return parsed if json_mode else text


def complete_kiro(
    prompt: str,
    *,
    system: str | None = None,
    model: str = "claude-opus-5.5",
    json_mode: bool = False,
    cache: bool = True,
    timeout: int = 300,
):
    """Run a no-tools Kiro CLI completion, with a provider-specific disk cache."""
    path = _cache_path(f"kiro:{model}", system, prompt, json_mode)
    if cache and path.exists():
        text = json.loads(path.read_text())["result"]
        return parse_json(text) if json_mode else text

    request = (system + "\n\n" if system else "") + prompt
    if json_mode:
        request += "\n\n" + JSON_INSTRUCTION
    cmd = [
        "kiro-cli",
        "chat",
        "--no-interactive",
        "--trust-tools=",
        "--model",
        model,
        "--output-format",
        "text",
        request,
    ]
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
    if proc.returncode != 0:
        details = proc.stderr.strip() or proc.stdout.strip() or "(no diagnostic output)"
        raise RuntimeError(f"kiro-cli exit {proc.returncode}: {details[:500]}")
    text = proc.stdout.strip()
    parsed = parse_json(text) if json_mode else text
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"result": text}))
    with _lock:
        usage_path = CACHE_DIR / "kiro_usage.jsonl"
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        with usage_path.open("a") as usage_file:
            usage_file.write(
                json.dumps(
                    {
                        "ts": datetime.now(UTC).isoformat(),
                        "model": model,
                        "duration_ms": round((time.monotonic() - started) * 1000),
                    }
                )
                + "\n"
            )
    return parsed


def _call_env(prompt, system, model, timeout, retries) -> dict:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            env = _run_cli(prompt, system, model, timeout)
            _log_usage(model, env)
            return env
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            last = e
            if attempt < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last}")


def complete_many(prompts: list[dict], max_workers: int = 4) -> list:
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda kw: complete(**kw), prompts))


def usage_summary() -> dict:
    out = {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "cost_usd": 0.0,
        "duration_ms": 0,
    }
    if not USAGE_FILE.exists():
        return out
    for line in USAGE_FILE.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        u = r.get("usage") or {}
        out["calls"] += 1
        out["input_tokens"] += u.get("input_tokens", 0) or 0
        out["output_tokens"] += u.get("output_tokens", 0) or 0
        out["cache_read_tokens"] += u.get("cache_read_input_tokens", 0) or 0
        out["cache_creation_tokens"] += u.get("cache_creation_input_tokens", 0) or 0
        out["cost_usd"] += r.get("cost_usd") or 0
        out["duration_ms"] += r.get("duration_ms") or 0
    return out
