"""Render SFT chats with the same generation prefix as inference."""

from __future__ import annotations

from numbers import Integral


def _chat_token_ids(tokenizer, messages, *, add_generation_prompt, tools):
    options = {} if tools is None else {"tools": tools}
    try:
        ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=False,
            **options,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"unsupported chat template: {exc}") from exc
    if not isinstance(ids, (list, tuple)) or not all(isinstance(token, Integral) and token >= 0 for token in ids):
        raise ValueError("unsupported chat template: expected a flat list of token IDs")
    return list(ids)


def generation_prefix(tokenizer, messages, *, tools=None) -> list[int]:
    """Render the prompt, including the header opening the assistant turn."""
    return _chat_token_ids(tokenizer, messages, add_generation_prompt=True, tools=tools)


def prepare_sft_example(
    tokenizer,
    messages: list[dict],
    *,
    max_seq_len: int,
    tools=None,
) -> tuple[list[int], int]:
    """Return tokens through the final assistant EOS, and the first target index."""
    if max_seq_len < 1:
        raise ValueError("max_seq_len must be positive")
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("expected a prompt and a final assistant message")
    content = messages[-1].get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("assistant content must be nonempty text")

    # The primary EOS identifies end of turn. Other generation stop IDs can
    # include an end-of-text or padding token (as in Qwen3).
    eos = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(eos, Integral) or eos < 0:
        raise ValueError("unsupported chat template: missing assistant EOS token ID")
    prefix = generation_prefix(tokenizer, messages[:-1], tools=tools)
    offset = len(prefix)
    if not offset:
        raise ValueError("unsupported chat template: empty generation prefix")
    full = _chat_token_ids(tokenizer, messages, add_generation_prompt=False, tools=tools)
    if full[:offset] != prefix:
        raise ValueError("generation prefix does not match the full chat tokens")
    try:
        eos_index = full.index(eos, offset)
    except ValueError as exc:
        raise ValueError("missing assistant EOS in the completion") from exc
    targets = full[offset:eos_index]
    if not targets or not tokenizer.decode(targets, skip_special_tokens=False).strip():
        raise ValueError("assistant content has no nonempty target tokens before EOS")
    end = eos_index + 1
    trailing = full[end:]
    if trailing and not tokenizer.decode(trailing, skip_special_tokens=False).isspace():
        raise ValueError("nonwhitespace tokens follow the first assistant EOS")
    if end > max_seq_len:
        raise ValueError(f"sequence length {end} exceeds max_seq_len={max_seq_len}")
    return full[:end], offset


def prepare_sft_dataset(tokenizer, records, *, max_seq_len: int) -> list[tuple[list[int], int]]:
    """Validate every row before training or batch padding."""
    if not records:
        raise ValueError("SFT dataset must not be empty")
    examples = []
    for index, record in enumerate(records):
        try:
            examples.append(
                prepare_sft_example(
                    tokenizer,
                    record["messages"],
                    max_seq_len=max_seq_len,
                    tools=record.get("tools"),
                )
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"SFT record {index}: {exc}") from exc
    return examples
