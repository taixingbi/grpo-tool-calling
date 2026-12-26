"""S0 (D-096): consistency of the committed pool audit and of facts the S0 reports rely on (CPU, no data needed)."""
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/S0_pool_audit.json"
REPORTS = ["skill_optimization_literature_review", "related_work_comparison_matrix", "skill_definition_and_scope",
           "research_gap_analysis", "cross_model_transfer_design", "skill_interference_analysis_plan",
           "controlled_experiment_design", "production_routing_architecture", "dataset_and_contamination_plan",
           "paper2_continual_skill_learning", "research_decision"]


def test_reports_exist():
    for r in REPORTS:
        assert (ROOT / f"reports/S0_{r}.md").is_file(), r


@pytest.mark.skipif(not AUDIT.exists(), reason="pool audit not run")
def test_pool_audit_consistent():
    d = json.loads(AUDIT.read_text())
    assert d["decision"] == "D-096"
    for reg, v in d["independent_by_region"].items():
        assert v["tool"] + v["no_call"] == v["total"]
        assert v["total"] == sum(c["n"] for c in d["independent_candidates"] if c["region"] == reg)
        rejected = sum(n for k, n in d["stats"].items() if k.startswith(f"{reg}_reject_"))
        assert d["stats"][f"eligible_{reg}"] == rejected + v["total"]
    assert d["eval_tool_requests_whose_gold_is_a_pt_train_sft_gold"] <= d["independent_by_region"]["eval"]["tool"]
    # no request text is stored: no "request" key and no long free-text string values (paths excepted)
    def walk(x):
        if isinstance(x, dict):
            assert "request" not in x
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            assert len(x) <= 80 or x.startswith("data/"), x[:40]
    walk(d)


def test_r_name_truncates_descriptions_at_400_chars():
    """S0_skill_definition_and_scope §1 / §3 rely on this rendering fact."""
    sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
    from routing import conditions as C
    assert "['description'][:400]" in inspect.getsource(C._routing_user)
