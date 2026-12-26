"""Paper 1 UTRB (D-093): incompatible prediction files and inconsistent evaluation configurations are rejected."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper1-post-training/benchmark"))
import utrb_validate as V  # noqa: E402

ITEMS = {"a.p000001.k5": {"label": "tool", "gold": ["t_1"], "candidates": [{"tool_id": "t_1"}, {"tool_id": "t_2"}]},
         "b.p000002.k5": {"label": "no_call", "gold": ["NO_CALL"], "candidates": [{"tool_id": "t_3"}, {"tool_id": "t_4"}]}}
MODELS = [{"id": "sft_orig", "availability": "recorded"}, {"id": "n9_e2", "availability": "NOT TRAINED"}]
JOINT = [{"id": "a.p000001.k5", "model": "sftconv", "cond": "R_name", "pred": "t_1", "outcome": "correct_tool"},
         {"id": "b.p000002.k5", "model": "sftconv", "cond": "R_name", "pred": "t_3", "outcome": "unnecessary_call"}]
FORCED = [{"id": "a.p000001.k5", "model": "sftconv", "cond": "R_name", "outcome": "forced_only", "forced": "t_2", "forced_outcome": "wrong_tool"}]


def run(rows, prot="joint", ids=tuple(ITEMS), **kw):
    return V.validate_predictions(rows, prot, ITEMS, list(ids), MODELS, **kw)


def test_valid_files_pass():
    assert run(JOINT) == "sft_orig"
    assert run(FORCED, "forced", ids=["a.p000001.k5"]) == "sft_orig"


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r[:1], "missing"),
    (lambda r: r + r[:1], "duplicated"),
    (lambda r: [dict(r[0], model="hn248"), r[1]], "more than one model"),
    (lambda r: [dict(x, model="mystery") for x in r], "not in the registry"),
    (lambda r: [dict(r[0], cond="R_id"), r[1]], "prompt condition"),
    (lambda r: [dict(r[0], outcome="wrong_tool"), r[1]], "inconsistent"),
    (lambda r: [dict(r[0], pred="t_9"), r[1]], "not a candidate"),
    (lambda r: [dict(r[0], outcome="forced_only"), r[1]], "forced-choice rows"),
])
def test_incompatible_joint_files_rejected(mutate, msg):
    with pytest.raises(ValueError, match=msg):
        run(mutate(copy.deepcopy(JOINT)))


def test_forced_rules():
    with pytest.raises(ValueError, match="NO_CALL is impossible"):
        run([dict(FORCED[0], forced="NO_CALL")], "forced", ids=["a.p000001.k5"])
    with pytest.raises(ValueError, match="joint rows"):
        run(JOINT[:1], "forced", ids=["a.p000001.k5"])
    with pytest.raises(ValueError, match="inconsistent"):
        run([dict(FORCED[0], forced_outcome="correct_tool")], "forced", ids=["a.p000001.k5"])


def test_dataset_hash_and_not_trained():
    with pytest.raises(ValueError, match="differs from the benchmark"):
        run(JOINT, dataset_sha="x", expected_sha="y")
    import utrb_registry as R
    R.ALIAS["e2_fake"] = "n9_e2"
    try:
        with pytest.raises(ValueError, match="NOT TRAINED"):
            run([dict(x, model="e2_fake") for x in JOINT])
    finally:
        del R.ALIAS["e2_fake"]


def test_scoring_rule():
    t, n = ITEMS["a.p000001.k5"], ITEMS["b.p000002.k5"]
    assert V.score("t_1", t) == "correct_tool" and V.score("t_2", t) == "wrong_tool" and V.score("NO_CALL", t) == "missed_call"
    assert V.score("NO_CALL", n) == "correct_no_call" and V.score("t_3", n) == "unnecessary_call" and V.score("INVALID", t) == "invalid_output"


@pytest.mark.parametrize("cfg,msg", [
    ({"cond": "R_name", "temperature": 0.7, "top_p": 1, "seed": 42}, "temperature"),
    ({"cond": "R_id", "temperature": 0, "top_p": 1, "seed": 42}, "cond"),
    ({"cond": "R_name", "temperature": 0, "top_p": 1, "seed": 42, "protocol": "forced", "allow_no_call": True}, "NO_CALL"),
    ({"cond": "R_name", "temperature": 0, "top_p": 1, "seed": 42, "protocol": "calibrated", "threshold_fit": "benchmark"}, "development"),
    ({"cond": "R_name", "temperature": 0, "top_p": 1, "seed": 42, "benchmark_labels_used_for": ["threshold"]}, "must not be used"),
])
def test_inconsistent_configs_rejected(cfg, msg):
    with pytest.raises(ValueError, match=msg):
        V.validate_config(cfg)
    assert V.validate_config({"cond": "R_name", "temperature": 0, "top_p": 1, "seed": 42, "protocol": "calibrated", "threshold_fit": "dev"})


def test_primary_benchmark_and_registry_if_present():
    man_p = ROOT / "paper1-post-training/benchmark/manifests/utrb_v1.json"
    src = ROOT / "data/processed/pt/n2/eval.jsonl"
    if not man_p.exists() or not src.exists():
        pytest.skip("UTRB manifest or N2 eval absent")
    man = json.loads(man_p.read_text())
    import collections
    per = collections.Counter(a["pid"] for a in man["annotations"].values())
    assert set(per.values()) == {5} and len(per) == man["requests"] == 568      # matched across K
    assert not set(man["excluded_pids"]) & set(per)
    models = json.loads((ROOT / "paper1-post-training/benchmark/registry/models.json").read_text())["models"]
    assert all(m["availability"] == "NOT TRAINED" for m in models if m["family"] == "n9")
    comp = ROOT / "results/UTRB_comparison.json"
    if comp.exists():
        c = json.loads(comp.read_text())
        assert not any(k.startswith("n9_") for k in c["joint"]) and not any(k.startswith("n9_") for k in c["forced"])  # never filled
        assert "kimi_k31" not in c["forced"]                    # no constrained decoding on Bedrock: never a forced cell
        for m in c["not_included"]:
            assert m not in c["joint"]                          # incomplete sources stay out of the table
    V.main()        # every file the primary table uses passes validation
