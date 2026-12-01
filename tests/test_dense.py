from memo_sleep.search import dense


def test_sections_ignore_fenced_headings_and_disambiguate():
    text = "---\ntitle: x\n---\nintro\n# A\ntext\n```py\n# not a heading\n```\n## B\nmore\n# A\nagain\n"
    assert [name for name, _, _ in dense.sections(text)] == ["(preamble)", "A", "A > B", "A#2"]


def test_longer_fence_needs_matching_close():
    text = "# H\n````\n```\n# inside\n````\n# Next\n"
    assert [name for name, _, _ in dense.sections(text)] == ["H", "Next"]


def test_section_spans_cover_text():
    text = "pre\n# One\nbody\n## Two\nmore"
    spans = dense.sections(text)
    assert "".join(text[a:b] for _, a, b in spans) == text
