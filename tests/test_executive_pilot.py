from memo_sleep.evaluation.executive_pilot import queries


def test_queries_parse_two_requests_or_use_original():
    original = "Where is max_concurrency configured?"
    assert queries("1. Find max_concurrency\n2. Find configuration keys", original) == [
        "Find max_concurrency",
        "Find configuration keys",
    ]
    assert queries("- Find max_concurrency", original) == [original, "Find max_concurrency"]
    assert queries("", original) == [original, original]
