"""Paper 1: router output parsing, outcome categories, variants, benchmark invariants."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
from routing.core import NO_CALL, metrics, outcome, parse_output  # noqa: E402
from routing.llm import VARIANTS, parse, variant  # noqa: E402

C = [{"tool_id": "t_ab12c", "name": "get_weather", "description": "Weather by city."},
     {"tool_id": "t_zz999", "name": "get_stock", "description": "Stock price."}]
EX_T = {"id": "a", "request": "weather in Oslo?", "candidates": C, "gold": ["t_ab12c"], "label": "tool"}
EX_N = {"id": "b", "request": "tell me a joke", "candidates": C, "gold": [NO_CALL], "label": "no_call"}


def test_parse_output_strict():
    assert parse_output("t_ab12c", C) == "t_ab12c"
    assert parse_output("`t_ab12c`.", C) == "t_ab12c"
    assert parse_output("NO_CALL", C) == NO_CALL
    assert parse_output("no_call", C) == NO_CALL
    assert parse_output("The tool is t_zz999", C) == "t_zz999"
    assert parse_output("get_weather", C) == "INVALID"            # names are not ids
    assert parse_output("t_ab12c or t_zz999", C) == "INVALID"     # two ids
    assert parse_output("t_ab12c NO_CALL", C) == "INVALID"
    assert parse_output("", C) == "INVALID"


def test_outcomes_mutually_exclusive_and_wrong_tool_not_hidden():
    assert outcome("t_ab12c", EX_T) == "correct_tool"
    assert outcome("t_zz999", EX_T) == "wrong_tool"
    assert outcome(NO_CALL, EX_T) == "missed_call"
    assert outcome("INVALID", EX_T) == "invalid_output"
    assert outcome(NO_CALL, EX_N) == "correct_no_call"
    assert outcome("t_ab12c", EX_N) == "unnecessary_call"
    m = metrics([EX_T, EX_N], {"a": "t_zz999", "b": NO_CALL})
    assert m["joint_accuracy"] == 0.5 and m["tool_call_recall"] == 1.0 and m["tool_selection_accuracy"] == 0.0
    assert sum(m["outcomes"].values()) == 2


def test_native_parse_maps_names_to_ids():
    assert parse('<tool_call>\n{"name": "get_stock", "arguments": {}}\n</tool_call>', EX_T, "native") == "t_zz999"
    assert parse("It is sunny.", EX_T, "native") == NO_CALL
    assert parse('<tool_call>\n{"name": "nope"}\n</tool_call>', EX_T, "native") == "INVALID"


def test_variants_keep_gold():
    for v in VARIANTS:
        e = variant(EX_T, v)
        g = [c for c in e["candidates"] if c["tool_id"] in e["gold"]]
        assert len(g) == 1 and g[0]["name"] == "get_weather", v
        assert len({c["tool_id"] for c in e["candidates"]}) == len(e["candidates"])
    assert variant(EX_T, "order_gold_last")["candidates"][-1]["name"] == "get_weather"


BENCH = ROOT / "data/processed/paper1/bench"


@pytest.mark.skipif(not (BENCH / "confirm.jsonl").exists(), reason="benchmark not built")
def test_benchmark_invariants():
    from p1b_build import tool_group
    from routing.core import norm_name
    train_names = {norm_name(c["name"]) for l in open(BENCH / "train.jsonl") for c in json.loads(l)["candidates"]}
    for split in ("dev", "confirm"):
        for l in open(BENCH / f"{split}.jsonl"):
            ex = json.loads(l)
            ids = [c["tool_id"] for c in ex["candidates"]]
            assert len(ids) == len(set(ids))
            if ex["label"] == "tool":
                assert len(ex["gold"]) == 1 and ex["gold"][0] in ids
            else:
                assert ex["gold"] == [NO_CALL]
            if ex["track"] != "unseen_family":
                assert all(tool_group(c["name"]) != "paper2" for c in ex["candidates"])
            if ex["track"] == "unseen_tool":
                assert all(norm_name(c["name"]) not in train_names for c in ex["candidates"])
