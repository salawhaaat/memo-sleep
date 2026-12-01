import sys
from types import ModuleType, SimpleNamespace

import pytest

from memo_sleep.evaluation import evaluate, report


def test_eval_tokenizer_uses_the_model_loaders_resolved_stop_ids(tmp_path, monkeypatch):
    utils = ModuleType("mlx_lm.utils")
    stop_ids = [151645, 151643]
    utils.load_config = lambda snapshot: {"eos_token_id": stop_ids}
    utils.load_tokenizer = lambda snapshot, *, eos_token_ids: (snapshot, eos_token_ids)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)

    assert evaluate._load_tokenizer({"path": str(tmp_path)}) == (tmp_path, stop_ids)


def test_citations_keep_code_and_require_a_paired_path_and_date():
    pair = {"path": "guides/file.mdx", "date": "2026-07-02"}
    item = {"allowed_citations": [pair], "origin_citation_exact": pair, "evidence_verified_citations": [pair]}
    code = "`[source: guides/file.mdx, 2026-07-02]`"
    invalid = "[source: guides/file.mdx, 2026-07-99]"
    body, score = evaluate.score_citations(f"{code} {invalid}", item)
    assert body == f"{code} {invalid}"
    assert not score["origin_citation_exact"]
    assert not score["citation_registry_valid"]
    assert score["malformed_annotations"] == [invalid]
    body, score = evaluate.score_citations(f"{code} [source: ./src/oss/langgraph/guides/file.mdx, 2026-07-02]", item)
    assert body == code
    assert score["origin_citation_exact"] and score["citation_evidence_verified"]


def test_excerpt_prioritizes_query_at_end_and_preserves_diff_sign():
    text = "- " + "unrelated " * 600 + "deprecated_api\n+ replacement_api"
    _, excerpt = evaluate.query_excerpt(text, "deprecated_api", signed=True)
    assert excerpt.startswith("-") and "deprecated_api" in excerpt
    assert len(excerpt) <= evaluate.MAX_EXCERPT


def test_grading_deduplicates_and_resumes_identical_requests(tmp_path):
    item = {"question": "What is the method name?", "reference": "new()", "old_reference": "old()"}
    case_id = evaluate.digest(evaluate.semantic_case(item, "new()"))
    row = {"item": item, "semantic_body": "new()", "semantic_case_id": case_id}
    run = SimpleNamespace(
        directory=tmp_path,
        protocol_sha="protocol",
        answers={"arm_a": (row, "first"), "arm_b": (row, "second")},
        answer_manifest=lambda: {"answers": ["first", "second"]},
    )
    grader = evaluate.CleanGrades(run, create=True, resume=False)
    assert list(grader.links.values()) == [case_id, case_id]
    (request,) = grader.export_pending().glob("*.json")
    blinded, _ = evaluate._read(request)
    assert blinded.keys() == {"system", "prompt", "prompt_sha256"}
    assert "arm_a" not in blinded["prompt"] and "arm_b" not in blinded["prompt"]
    responses = tmp_path / "responses"
    responses.mkdir()
    response = responses / request.name
    response.write_text('{"labels": []}')
    grader.import_responses(responses)
    grader.import_responses(responses)
    assert grader.next_attempt["0000"] == 1
    resumed = evaluate.CleanGrades(run, create=True, resume=True)
    assert list(resumed.export_pending().glob("*.json")) == [request]
    response.write_text('{"labels": [{"id": 1, "label": "correct", "reason": "Names the new method."}]}')
    resumed.import_responses(responses)
    resumed.import_responses(responses)
    assert resumed.next_attempt["0000"] == 2
    assert resumed.completion()["scored_answer_count"] == 2
    assert len(resumed.labels) == 1
    resumed.verify()
    attempt = next((tmp_path / "grade" / "attempts").glob("*-000001.json"))
    attempt.write_text("{}")
    with pytest.raises(ValueError, match="Invalid artifact envelope"):
        evaluate.CleanGrades(run, create=False, resume=True)


def test_paired_and_coverage_counts():
    counts = report._paired({"a": True, "b": True, "c": False}, {"a": False, "b": True, "c": True})
    assert counts == {
        "pairs": 3,
        "retained_correct": 1,
        "lost_correct": 1,
        "gained_correct": 1,
        "both_incorrect": 0,
        "difference_pp": 0.0,
    }
    item = {"old_reference": None}
    citation = dict(
        origin_citation_exact=True,
        registry_citation_eligible=False,
        citation_registry_valid=False,
        citation_evidence_verified=None,
    )
    counts = report._counts([({"item": item, "citation": citation}, "correct")])
    assert counts["correct"] == counts["origin_exact"] == 1
    assert counts["proxy_eligible"] == counts["correct_and_proxy_valid"] == 0


def test_generation_recovers_published_cache_without_answer(tmp_path, monkeypatch):
    class Tokenizer:
        eos_token_ids = [0]

        def apply_chat_template(self, messages, **_):
            return list(messages[-1]["content"].encode())

        def decode(self, tokens):
            return bytes(tokens).decode()

    item = {
        "qid": "stable",
        "night": 0,
        "question": "What is the method?",
        "reference": "new()",
        "old_reference": None,
        "allowed_citations": [],
        "origin_citation_exact": {"path": "example.mdx", "date": "2026-06-29"},
    }
    case = evaluate.Case("base", "primary", item, 0)
    run = evaluate.CleanEvaluation.__new__(evaluate.CleanEvaluation)
    run.directory = tmp_path
    run.cases = [case]
    run.expected = {case.key: case}
    run.stages = {}
    run.corpus = SimpleNamespace(index_metadata={})
    run.base_identity = {"revision": "fixture"}
    run.tokenizer = Tokenizer()
    run.protocol_sha = "protocol"
    identity, _ = run._prepare(case)
    generation_id = evaluate.digest(identity)
    text = "new()"
    result = {
        "raw_returned_text": text,
        "strip_think_text": text,
        "returned_token_ids": list(text.encode()),
        "returned_token_count": len(text),
        "api_generation_tokens": len(text),
        "generation_seconds": 1,
        "api_peak_gb_decimal": 0,
    }
    evaluate._publish(tmp_path / "generations" / f"{generation_id}.json", {"identity": identity, "result": result})
    monkeypatch.setattr(evaluate, "_load_reader", lambda *_: pytest.fail("Generation was already cached"))
    run.generate()
    run.load_answers(complete=True)
    assert run.answers[case.key][0]["generated_here"] is True
    assert run.answers[case.key][0]["semantic_body"] == text
