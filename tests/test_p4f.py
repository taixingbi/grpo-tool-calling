"""Phase 4-F: prompt formats, executed GSM8K-with-tools tasks and termination metrics."""
import json
from pathlib import Path

import pytest

from src.environment.env import TaskStore
from src.environment.rollout import PLAIN_CONTEXT, SYSTEM_PROMPT, GenResult, initial_messages, run_episode, scripted_generator

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "data/processed/p3/tasks_full.jsonl"
GSM = ROOT / "data/processed/p4f/gsm_tools_tasks.jsonl"


class Tok:  # minimal stand-in: rollout only renders and counts tokens
    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False):
        return json.dumps(messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_env_format_unchanged_and_plain_has_no_system_prompt():
    assert initial_messages("hi") == [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "hi"}]
    m = initial_messages("hi", "plain")
    assert m == [{"role": "user", "content": PLAIN_CONTEXT + "hi"}]
    with pytest.raises(ValueError):
        initial_messages("hi", "other")


@pytest.mark.skipif(not TASKS.exists(), reason="P3 tasks not built")
def test_oracle_succeeds_in_both_formats():
    tasks = [json.loads(l) for l in open(TASKS)][:200]
    store = TaskStore(tasks)
    gen = scripted_generator(store)
    for t in tasks[:60]:
        for fmt in ("env", "plain"):
            r = run_episode(store, t["task_id"], gen(t["task_id"]), Tok(), prompt_format=fmt)
            assert r["validation"]["success"], (t["task_id"], fmt)
            assert r["prompt_format"] == fmt
            assert (r["messages"][0]["role"] == "system") == (fmt == "env")


@pytest.mark.skipif(not GSM.exists(), reason="P4-F eval suites not built")
def test_gsm_tools_tasks_and_metrics():
    from scripts.p4f_metrics import gsm_correct, gsm_tools
    tasks = [json.loads(l) for l in open(GSM)]
    assert sum(t["split"] == "p4f_gsm_dev" for t in tasks) == 100 and sum(t["split"] == "p4f_gsm_confirm" for t in tasks) == 250
    store = TaskStore(tasks)
    t = tasks[0]
    gold = t["hidden"]["checks"][0]["any_of"][0]

    def answer(text):
        return lambda prompt, turn, sample: GenResult(text, 1, 1, 0.0, "stop")
    good = run_episode(store, t["task_id"], answer(f"Step by step...\n#### {gold}"), Tok())
    bad = run_episode(store, t["task_id"], answer("#### 123456789"), Tok())
    assert good["validation"]["success"] and gsm_correct(good["final_answer"], gold) and not gsm_correct(bad["final_answer"], gold)
    m = gsm_tools([good, bad], {t["task_id"]: t})
    assert m["accuracy"]["k"] == 1 and m["classes"]["direct"]["k"] == 2 and m["failures"]["reasoning"] == 1


def test_termination_metrics_on_synthetic_traces():
    from scripts.p4f_metrics import bfcl_mt, env_termination
    task = {"hidden": {"tool_need": "required", "oracle": {"steps": [{"tool": "a"}, {"tool": "b"}]}}}
    ok = {"name": "evidence", "passed": True}
    no = {"name": "evidence", "passed": False}

    def ep(tid, reason, checks, n_ok, trace):
        return {"task_id": tid, "termination_reason": reason, "trace": trace,
                "validation": {"checks": checks, "n_ok_calls": n_ok, "n_redundant_calls": 0, "required_tools_missing": []}}
    s = {"tool": "a", "arguments": {"x": 1}, "status": "ok"}
    rows = [ep("t1", "final_answer", [ok], 2, [s, {"tool": "b", "arguments": {}, "status": "ok"}]),   # correct
            ep("t2", "final_answer", [no], 1, [s]),                                                    # premature
            ep("t3", "max_turns", [no], 3, [s, s, s])]                                                 # forced, 2 repeats
    m = env_termination(rows, {"t1": task, "t2": task, "t3": task})
    assert m["correct_termination"]["k"] == 1 and m["premature_termination"]["k"] == 1
    assert m["force_termination"]["k"] == 1 and m["repeated_identical_after_success"]["k"] == 2
    mt = bfcl_mt([{"id": "x", "force_quit": True, "result": [["<tool_call>A", "<tool_call>A", "done"]]}], {"x": {"valid": False}})
    assert mt["force_termination"]["k"] == 1 and mt["consecutive_identical_calls"]["k"] == 1
