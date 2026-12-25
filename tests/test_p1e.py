"""P1-E (Paper 1): prompt conditions, decision rules, evaluation helpers and fresh-set invariants."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402
from routing import evalx as X  # noqa: E402
from routing.core import NO_CALL  # noqa: E402

EX = {"id": "x", "request": "weather in Paris", "label": "tool", "gold": ["t_aaaaa"], "track": "std",
      "candidates": [{"tool_id": "t_aaaaa", "name": "get_weather", "description": "Current weather for a city."},
                     {"tool_id": "t_bbbbb", "name": "get_stock", "description": "Stock price."},
                     {"tool_id": "t_ccccc", "name": "get_weather", "description": "Duplicate name, other tool."}]}
TOK = ROOT / "data/raw/qwen25_1p5b_tokenizer"


def test_identifiers_unique_and_mapped():
    ids = C.identifiers(EX, "R_name")
    assert list(ids) == ["get_weather", "get_stock", "get_weather_2"]
    assert ids["get_weather_2"] == "t_ccccc"
    assert C.identifiers(EX, "R_id") == {"t_aaaaa": "t_aaaaa", "t_bbbbb": "t_bbbbb", "t_ccccc": "t_ccccc"}


def test_parse_greedy_routing_and_native():
    assert C.parse_greedy("t_bbbbb", EX, "R_id") == "t_bbbbb"
    assert C.parse_greedy("NO_CALL", EX, "R_id") == NO_CALL
    assert C.parse_greedy("get_weather_2", EX, "R_name") == "t_ccccc"
    assert C.parse_greedy("get_weather", EX, "RJ_name") == "t_aaaaa"
    assert C.parse_greedy("weather tool", EX, "R_name") == "INVALID"
    assert C.parse_greedy('<tool_call>\n{"name": "get_stock", "arguments": {}}', EX, "N_name") == "t_bbbbb"
    assert C.parse_greedy('<tool_call>\n{"name": "t_ccccc", "argu', EX, "N_id") == "t_ccccc"
    assert C.parse_greedy('<tool_call>\n{"name": "unknown_fn"}', EX, "N_name") == "INVALID"
    assert C.parse_greedy("It is sunny.", EX, "N_name") == NO_CALL
    assert C.parse_greedy("NO_CALL", EX, "N_name_nc") == NO_CALL


def test_first_token_probs():
    lp = {"t": math.log(0.7), "NO": math.log(0.2), "I": math.log(0.1)}
    pc, pn, po = C.first_token_probs(lp, EX, "R_id")
    assert abs(pc - 0.7) < 1e-9 and abs(pn - 0.2) < 1e-9 and abs(po - 0.1) < 1e-9
    pc, pn, _ = C.first_token_probs({"<tool_call>": math.log(0.9), "The": math.log(0.05)}, EX, "N_name")
    assert abs(pc - 0.9) < 1e-9 and abs(pn - 0.1) < 1e-9
    pc, pn, _ = C.first_token_probs({"get": math.log(0.5), "N": math.log(0.3)}, EX, "R_name")
    assert abs(pc - 0.5) < 1e-9 and abs(pn - 0.3) < 1e-9


@pytest.mark.skipif(not TOK.exists(), reason="tokenizer not available")
def test_R_id_reproduces_original_routing_prompt():
    from transformers import AutoTokenizer
    from routing import llm as L
    tok = AutoTokenizer.from_pretrained(str(TOK))
    assert C.render(tok, EX, "R_id") == L.render(tok, EX, "zero")
    uniq = dict(EX, candidates=EX["candidates"][:2])          # native names must be unique to be identical
    assert C.render(tok, uniq, "N_name") == L.render(tok, uniq, "native")
    nid = C.render(tok, EX, "N_id")
    assert '"name": "t_aaaaa"' in nid and "get_weather: Current weather" in nid
    assert C.NC_RULE.strip() in C.render(tok, EX, "R_id_nc")
    assert "NO_CALL" in C.render(tok, EX, "N_name_nc")


def test_outcome_x_multi_gold_and_ambiguous():
    ex = dict(EX, gold=["t_aaaaa", "t_ccccc"])
    assert X.outcome_x("t_ccccc", ex) == "correct_tool"
    amb = dict(EX, label="no_call", gold=[NO_CALL], acceptable=[NO_CALL, "t_aaaaa"])
    assert X.outcome_x("t_aaaaa", amb) == "correct_tool"
    assert X.outcome_x(NO_CALL, amb) == "correct_no_call"
    assert X.outcome_x("t_bbbbb", amb) == "unnecessary_call"
    assert X.outcome_x("t_zzzzz", EX) == "invalid_output"


def test_fit_threshold_maximises_dev_accuracy():
    exs = [dict(EX, id=str(i), label="tool" if i % 2 else "no_call", gold=["t_aaaaa"] if i % 2 else [NO_CALL]) for i in range(10)]
    vals = [0.9 if i % 2 else 0.2 for i in range(10)]
    t = X.fit_threshold(vals, lambda v, t, i: "t_aaaaa" if v >= t else NO_CALL, exs)
    assert 0.2 < t <= 0.9


def test_paired_bootstrap_and_mcnemar():
    a, b = [1] * 60 + [0] * 40, [1] * 50 + [0] * 50
    r = X.paired_bootstrap(a, b, B=500)
    assert abs(r["delta"] - 0.1) < 1e-9 and r["ci95"][0] <= 0.1 <= r["ci95"][1]
    r2 = X.paired_bootstrap(a, b, clusters=[i // 2 for i in range(100)], B=500)
    assert r2["n_clusters"] == 50
    assert X.mcnemar(a, b)["b10"] == 10 and X.mcnemar(a, b)["p"] < 0.01


def test_calibration_helpers():
    p, y = [0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]
    e = X.ece_brier(p, y)
    assert e["brier"] < 0.05
    ab = X.platt_fit([0.99, 0.98, 0.97, 0.6], [1, 0, 1, 0])
    assert len(ab) == 2


BE = ROOT / "data/processed/paper1/bench_e"


@pytest.mark.skipif(not (BE / "confirm.jsonl").exists(), reason="P1-E sets not built")
def test_fresh_sets_invariants():
    sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
    sys.path.insert(0, str(ROOT))
    from p1b_build import tool_group
    from scripts.p4g_audit import skeleton
    sk = {}
    for s in ("dev", "confirm"):
        for l in open(BE / f"{s}.jsonl"):
            e = json.loads(l)
            ids = [c["tool_id"] for c in e["candidates"]]
            assert len(ids) == len(set(ids))
            assert all(tool_group(c["name"]) != "paper2" for c in e["candidates"])
            assert e["label"] == "no_call" or all(g in ids for g in e["gold"])
            if e["track"] == "ambiguous":
                assert e["acceptable"][0] == NO_CALL and len(e["acceptable"]) >= 2
            sk.setdefault(skeleton(e["request"]), set()).add(s)
    assert all(len(v) == 1 for v in sk.values())
    old = {skeleton(json.loads(l)["request"]) for s in ("train", "dev", "confirm")
           for l in open(ROOT / f"data/processed/paper1/bench/{s}.jsonl")}
    assert not old & set(sk)
