import pytest

from memo_sleep.memory.tokenization import generation_prefix, prepare_sft_dataset, prepare_sft_example

MESSAGES = [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Question?"},
    {"role": "assistant", "content": "!"},
]


class Tokenizer:
    eos_token_id = 7
    eos_token_ids = {7, 8}

    def __init__(self, *, prompt=(1, 7, 2), full=(1, 7, 2, 0, 7, 5)):
        self.prompt = prompt
        self.full = full
        self.calls = []

    def apply_chat_template(self, messages, *, add_generation_prompt, **options):
        self.calls.append((messages, options))
        return self.prompt if add_generation_prompt else self.full

    def decode(self, tokens, *, skip_special_tokens):
        assert not skip_special_tokens
        pieces = {0: "!", 5: "\n ", 7: "<eot>", 8: "<endoftext>"}
        return "".join(pieces.get(token, "text") for token in tokens)


def test_preparation_shares_inference_prefix_and_trims_only_trailing_whitespace():
    tokenizer = Tokenizer()
    tools = [{"type": "function", "function": {"name": "search"}}]
    tokens, offset = prepare_sft_example(tokenizer, MESSAGES, max_seq_len=5, tools=tools)
    assert tokens == [1, 7, 2, 0, 7]
    assert tokens[:offset] == generation_prefix(tokenizer, MESSAGES[:-1], tools=tools)
    assert tokens[offset:] == [0, 7]
    for (actual_messages, options), expected_messages in zip(
        tokenizer.calls,
        (MESSAGES[:-1], MESSAGES, MESSAGES[:-1]),
        strict=True,
    ):
        assert actual_messages == expected_messages
        assert options == {"tools": tools, "tokenize": True, "return_dict": False}


@pytest.mark.parametrize(
    ("tokenizer", "cap", "error"),
    [
        (Tokenizer(prompt=(1, 2, 2)), 5, "generation prefix does not match"),
        (Tokenizer(prompt=()), 5, "empty generation prefix"),
        (Tokenizer(full="not token IDs"), 5, "unsupported chat template"),
        (Tokenizer(), 4, "sequence length 5 exceeds max_seq_len=4"),
        (Tokenizer(full=(1, 7, 2, 7)), 5, "no nonempty target tokens"),
        (Tokenizer(full=(1, 7, 2, 5, 7)), 5, "no nonempty target tokens"),
        (Tokenizer(full=(1, 7, 2, 0, 8)), 5, "missing assistant EOS"),
        (Tokenizer(full=(1, 7, 2, 0, 7, 5, 8)), 5, "nonwhitespace tokens follow"),
        (Tokenizer(full=(1, 7, 2, 0, 7, 5, 7)), 5, "nonwhitespace tokens follow"),
    ],
)
def test_preparation_rejects_invalid_rendered_templates(tokenizer, cap, error):
    with pytest.raises(ValueError, match=error):
        prepare_sft_example(tokenizer, MESSAGES, max_seq_len=cap)


def test_dataset_reports_invalid_assistant_content_at_its_input_index():
    invalid_messages = [*MESSAGES[:-1], {"role": "assistant", "content": " \n"}]
    records = [{"messages": MESSAGES}, {"messages": invalid_messages}]
    with pytest.raises(ValueError, match="SFT record 1: assistant content must be nonempty"):
        prepare_sft_dataset(Tokenizer(), records, max_seq_len=5)
