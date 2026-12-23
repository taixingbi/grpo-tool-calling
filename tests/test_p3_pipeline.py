"""Phase 3 evaluation pipeline tests: IFEval-lite checks, BFCL multi-turn sidecar safety,
rollout -> metrics with a scripted policy."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BFCL_PY = ROOT / ".venv-bfcl/bin/python"
ENTRIES = ROOT / "data/processed/p3/bfcl_mt_entries.jsonl"


def test_ifeval_lite_checks():
    from src.evaluation.ifeval_lite import check, score, supported
    assert check("punctuation:no_comma", {}, "no commas here", "")
    assert not check("punctuation:no_comma", {}, "a, b", "")
    assert check("length_constraints:number_words", {"relation": "at least", "num_words": 3}, "one two three", "")
    assert check("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n* b\n", "")
    assert check("startend:end_checker", {"end_phrase": "Any other questions?"}, "Text. Any other questions?", "")
    assert check("detectable_format:json_format", {}, "```json\n{\"a\": 1}\n```", "")
    assert check("combination:two_responses", {}, "first ****** second", "")
    assert check("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hi\nP.S. bye", "")
    assert check("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "a *** b", "")
    assert not supported({"instruction_id_list": ["language:response_language"]})
    r = {"instruction_id_list": ["change_case:english_lowercase", "keywords:existence"],
         "kwargs": [{}, {"keywords": ["cat"]}], "prompt": "p"}
    assert score(r, "the cat sat")["prompt_strict"] and not score(r, "The cat sat")["prompt_strict"]


@pytest.mark.skipif(not (BFCL_PY.exists() and ENTRIES.exists()), reason="needs .venv-bfcl and exported entries")
def test_bfcl_sidecar_executes_literals_only_and_isolates_entries():
    e = json.loads(ENTRIES.open().readline())
    p = subprocess.Popen([str(BFCL_PY), "-I", str(ROOT / "scripts/bfcl_mt/sidecar.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, cwd=str(ROOT))

    def call(m):
        p.stdin.write(json.dumps(m) + "\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())
    init = {"op": "init", "initial_config": e["initial_config"], "involved_classes": e["involved_classes"], "long_context": False}
    assert call({**init, "key": "a"})["ok"] and call({**init, "key": "b"})["ok"]
    r = call({"op": "exec", "key": "a", "calls": ["cd(folder='document')", "__import__('os').system('echo x')",
                                                  "len(str(__builtins__))", "not_a_method(x=1)", "kill(x=1)"]})["results"]
    assert "document" in r[0]
    assert r[1].startswith("Error during execution: unsupported call") and r[2].startswith("Error during execution: unsupported call")
    assert r[3] == "Error during execution: name 'not_a_method' is not defined"
    assert r[4] == "Error during execution: Function call kill is not allowed."
    # entry b is unaffected by a's cd; a re-init under a new key starts fresh
    assert "document" in call({"op": "exec", "key": "b", "calls": ["cd(folder='document')"]})["results"][0]
    assert "No such file" in call({"op": "exec", "key": "a", "calls": ["cd(folder='document')"]})["results"][0]
    call({"op": "drop", "key": "a"})
    assert call({**init, "key": "a"})["ok"]
    assert "document" in call({"op": "exec", "key": "a", "calls": ["cd(folder='document')"]})["results"][0]
    p.stdin.close()
    p.wait(timeout=30)


def test_rollout_to_metrics_with_scripted_policy():
    from transformers import AutoTokenizer

    from scripts.p3_evaluate import aggregate, episode_metrics, failure_reason
    from src.environment import taskgen
    from src.environment.env import TaskStore
    from src.environment.rollout import GenResult, public_messages_ok, run_episode, scripted_generator
    tok_dir = ROOT / "data/raw/qwen25_1p5b_tokenizer"
    if not tok_dir.exists():
        pytest.skip("tokenizer not downloaded")
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    tasks = taskgen.pilot()[::5]
    st = TaskStore(tasks)
    gf = scripted_generator(st)
    good = [run_episode(st, t["task_id"], gf(t["task_id"]), tok) for t in tasks]
    assert all(r["validation"]["success"] for r in good)
    assert all(public_messages_ok(t, r["messages"]) for t, r in zip(tasks, good))
    clar = lambda p, turn, s: GenResult("Which one do you mean?", 1, 1, 0.0, "stop")  # noqa: E731
    bad = [run_episode(st, t["task_id"], clar, tok) for t in tasks]
    agg_g = aggregate([episode_metrics(t, r) for t, r in zip(tasks, good)])
    agg_b = aggregate([episode_metrics(t, r) for t, r in zip(tasks, bad)])
    assert agg_g["task_success"]["rate"] == 1.0 and agg_b["task_success"]["rate"] == 0.0
    assert agg_b["unnecessary_clarification_rate"]["rate"] == 1.0
    reasons = {failure_reason(t, r) for t, r in zip(tasks, bad) if t["hidden"]["expected_decision"] == "tool"}
    assert reasons == {"unnecessary_clarification"}
    # malformed tool call is recorded, counted, never executed
    mal = lambda p, turn, s: GenResult('<tool_call>\n{"name": "get_email", "arguments": \n</tool_call>' if turn == 0 else "ok", 1, 1, 0.0, "stop")  # noqa: E731
    r = run_episode(st, tasks[0]["task_id"], mal, tok)
    assert r["trace"][0]["error"]["code"] == "MALFORMED_TOOL_CALL" and r["validation"]["n_invalid_calls"] == 1


def test_reward_components_and_explicit_weights():
    from src.environment import taskgen
    from src.environment.env import TaskStore
    from src.environment.policies import oracle, run_script
    from src.rewards.env_reward import NUMERIC, combine, components
    t = taskgen.make_task("G1_transient_retry", 0, "x", 0, 5)
    st = TaskStore([t])
    good = oracle(st, t["task_id"])
    c = components(good, good["trace"])
    assert c.task_success == 1 and c.recovery_outcome == "recovered" and c.failed_hard_checks == ()
    bad = run_script(st, t["task_id"], t["hidden"]["oracle"]["steps"][:1], "It failed.")
    cb = components(bad, bad["trace"])
    assert cb.task_success == 0 and cb.recovery_outcome == "not_recovered" and "evidence" in cb.failed_hard_checks
    with pytest.raises(ValueError):
        combine(c, {"task_success": 1.0})  # weights must be explicit and complete
    w = {k: 0.0 for k in NUMERIC}
    w["task_success"] = 1.0
    assert combine(c, w) == 1.0 and combine(cb, w) == 0.0
    assert combine(cb, w, {"not_recovered": -0.5}) == -0.5
