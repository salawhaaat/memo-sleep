from memo_sleep.evaluation.compare import CONTEXT, pack, render_evidence


class CharacterTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text)

    def decode(self, tokens):
        return "".join(tokens)


def test_pack_keeps_current_and_history_under_the_shared_token_limit():
    tokenizer = CharacterTokenizer()
    revision = "0123456789abcdef"
    sources = [
        {"kind": "snapshot", "path": "active.mdx", "revision": revision, "excerpt": "a" * 500},
        {"kind": "signed_hunk", "path": "old.mdx", "revision": revision, "excerpt": "- old\n+ new\n" + "b" * 500},
    ]
    rendered = render_evidence(tokenizer, "What changed?", sources, "2026-07-01")
    packed = pack(tokenizer, [rendered, rendered])
    assert len(packed) <= CONTEXT
    assert packed.count("snapshot | active.mdx") == 2
    assert packed.count("signed_hunk | old.mdx") == 2
    assert packed.count("- old\n+ new") == 2
