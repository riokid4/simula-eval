import json
import pytest
from simula_eval.llm import extract_json


def test_extract_json_handles_raw_and_fenced():
    raw = json.dumps({"factors": ["Intent", "Audio"]})
    assert extract_json(raw) == {"factors": ["Intent", "Audio"]}

    fenced = 'Sure!\n```json\n{"is_correct": true, "reason": "ok"}\n```\nDone.'
    assert extract_json(fenced) == {"is_correct": True, "reason": "ok"}

    embedded = 'Result: {"scores": {"scn_1": 8.0}}'
    assert extract_json(embedded) == {"scores": {"scn_1": 8.0}}


def test_extract_json_raises_on_invalid():
    with pytest.raises(ValueError):
        extract_json("no json here at all")
