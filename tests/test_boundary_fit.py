import json

import pytest

from memo_sleep.experiments.boundary_fit import read_schedule


def test_fit_schedule_keeps_identical_fresh_and_incremental_rows(tmp_path):
    path = tmp_path / "data.json"
    first = {
        "row_id": "a",
        "origin_night": 0,
        "messages": [{"role": "user", "content": "Which value?"}, {"role": "assistant", "content": "A"}],
    }
    stages = [{"night": 0, "fresh": [first], "wake": [], "replay": []}]
    for night in (1, 4, 7):
        current = {**first, "row_id": str(night), "origin_night": night}
        stages.append({"night": night, "fresh": [first, current], "wake": [current], "replay": [first]})
    path.write_text(json.dumps({"stages": stages}))
    assert list(read_schedule(path)) == [0, 1, 4, 7]

    stages[1]["wake"][0] = {**stages[1]["wake"][0], "fact_id": "different"}
    path.write_text(json.dumps({"stages": stages}))
    with pytest.raises(ValueError, match="different from fresh"):
        read_schedule(path)
