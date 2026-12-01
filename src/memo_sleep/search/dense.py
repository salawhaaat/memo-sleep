"""MiniLM encoder, heading-aware chunker and chunk index for vector-rag-v1."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "results" / "vector-rag-v1"
DEPS = OUT / "deps"
CONFIG_DIR = OUT / "model-config"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ONNX_SHA256 = "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"
MAX_CONTENT_TOKENS = 224
OVERLAP = 32
MAX_CHARS = 2400
ENCODER_LIMIT = 256
THREADS = 4
TOP_K = 4

FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_dir() -> Path:
    return Path((OUT / "model-path.txt").read_text().strip())


# ---------------------------------------------------------------- encoder


def _import_ort():
    if str(DEPS) not in sys.path:
        sys.path.append(str(DEPS))  # appended: the project venv's numpy wins
    import onnxruntime

    return onnxruntime


def encoder_identity() -> dict:
    snapshot = model_dir()
    files = {
        "onnx/model_qint8_arm64.onnx": file_sha(snapshot / "onnx" / "model_qint8_arm64.onnx"),
        "tokenizer.json": file_sha(snapshot / "tokenizer.json"),
    }
    for path in sorted(CONFIG_DIR.rglob("*")):
        if path.is_file():
            files[path.relative_to(CONFIG_DIR).as_posix()] = file_sha(path)
    if files["onnx/model_qint8_arm64.onnx"] != ONNX_SHA256:
        raise ValueError("ONNX weights do not match the pinned LFS sha256")
    modules = json.loads((CONFIG_DIR / "modules.json").read_text())
    pooling = json.loads((CONFIG_DIR / "1_Pooling" / "config.json").read_text())
    sbert = json.loads((CONFIG_DIR / "sentence_bert_config.json").read_text())
    if (
        [m["type"].rsplit(".", 1)[-1] for m in modules] != ["Transformer", "Pooling", "Normalize"]
        or not pooling["pooling_mode_mean_tokens"]
        or pooling["pooling_mode_cls_token"]
        or pooling["pooling_mode_max_tokens"]
        or sbert["max_seq_length"] != ENCODER_LIMIT
    ):
        raise ValueError("Official pooling/normalize settings differ from the implementation")
    ort = _import_ort()
    return {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": REVISION,
        "files": files,
        "pooling": "attention-masked mean, L2 normalize",
        "max_tokens_with_special": ENCODER_LIMIT,
        "onnxruntime": ort.__version__,
        "threads": THREADS,
        "batch_size": 1,
    }


class Encoder:
    def __init__(self):
        started = time.perf_counter()
        import numpy as np
        from tokenizers import Tokenizer

        ort = _import_ort()
        self.np = np
        self.identity = encoder_identity()
        self.identity_sha = sha(self.identity)
        snapshot = model_dir()
        self.tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(snapshot / "onnx" / "model_qint8_arm64.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.load_seconds = time.perf_counter() - started
        self.tokens_embedded = 0

    def content_tokens(self, text: str):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def special_length(self, text: str) -> int:
        return len(self.tokenizer.encode(text).ids)

    def cache_key(self, text: str) -> str:
        return sha([self.identity_sha, text])

    def embed(self, text: str):
        np = self.np
        encoding = self.tokenizer.encode(text)
        ids = encoding.ids
        if len(ids) > ENCODER_LIMIT:
            raise ValueError(f"Encoder input has {len(ids)} tokens > {ENCODER_LIMIT}; refusing to truncate")
        self.tokens_embedded += len(ids)
        feed = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([encoding.type_ids], dtype=np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], feed)[0][0]
        mask = feed["attention_mask"][0].astype(np.float32)[:, None]
        pooled = (hidden * mask).sum(axis=0) / max(float(mask.sum()), 1e-9)
        return (pooled / max(float(np.linalg.norm(pooled)), 1e-12)).astype(np.float32)


# ---------------------------------------------------------------- chunking


def sections(text: str) -> list[tuple[str, int, int]]:
    """(heading_path, start, end) character spans following the protocol rule."""
    spans = []
    stack: list[tuple[int, str]] = []
    current, start = "(preamble)", 0
    seen: dict[str, int] = {}
    fence = None
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if fence is not None:
            match = FENCE.match(body)
            if match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and body[match.end() :].strip() == "":
                fence = None
        else:
            match = FENCE.match(body)
            if match:
                fence = match[1]
            else:
                heading = HEADING.match(body)
                if heading:
                    if offset > start or current != "(preamble)":
                        spans.append((current, start, offset))
                    level = len(heading[1])
                    stack = [entry for entry in stack if entry[0] < level] + [(level, heading[2].strip())]
                    current, start = " > ".join(title for _, title in stack), offset
        offset += len(line)
    spans.append((current, start, offset))
    named = []
    for path, left, right in spans:
        seen[path] = seen.get(path, 0) + 1
        named.append((path if seen[path] == 1 else f"{path}#{seen[path]}", left, right))
    return named


@dataclass
class Chunk:
    chunk_id: str
    path: str
    heading: str
    ordinal: int
    text: str


def chunk_file(path: str, text: str, encoder: Encoder) -> list[Chunk]:
    chunks = []
    for heading, left, right in sections(text):
        section = text[left:right]
        encoding = encoder.content_tokens(section)
        tokens, offsets = encoding.tokens, encoding.offsets
        n = len(tokens)
        if n == 0:
            continue

        def cont(i):
            return i < n and tokens[i].startswith("##")

        s, ordinal = 0, 0
        while True:
            e = min(s + MAX_CONTENT_TOKENS, n)
            while e < n and e > s + 1 and cont(e):
                e -= 1
            while e > s + 1 and offsets[e - 1][1] - offsets[s][0] > MAX_CHARS:
                e -= 1
                while e < n and e > s + 1 and cont(e):
                    e -= 1
            chunk_text = section[offsets[s][0] : offsets[e - 1][1]]
            if len(chunk_text) > MAX_CHARS:
                raise ValueError(f"Chunk exceeds {MAX_CHARS} characters: {path} {heading}")
            length = encoder.special_length(chunk_text)
            if length > ENCODER_LIMIT:
                raise ValueError(f"Chunk has {length} encoder tokens: {path} {heading} {ordinal}")
            chunks.append(Chunk(f"{path}::{heading}::{ordinal}", path, heading, ordinal, chunk_text))
            if e >= n:
                break
            s = max(e - OVERLAP, s + 1)
            while s < n - 1 and cont(s):
                s += 1
            ordinal += 1
    return chunks
