"""Official BFCL multi-turn scoring with the safe executor (runs in .venv-bfcl).

  equivalence : ground-truth calls through the official eval executor vs safe_exec, turn by turn
                (execution results and public instance state must match), then the official
                checker fed ground truth as the model answer must accept every entry.
  score       : official `_evaluate_single_multi_turn_entry` (decode -> force-terminate check ->
                multi_turn_checker: per-turn state check + execution-response check) with
                `execute_multi_turn_func_call` replaced by safe_exec and a fresh registry per entry.
                Decoding mirrors QwenFCHandler.decode_execute except that a string-typed tool-call
                item is a decode failure instead of being passed to eval().
Usage:
  .venv-bfcl/bin/python -I scripts/bfcl_mt/score.py equivalence ENTRIES.jsonl OUT.json
  .venv-bfcl/bin/python -I scripts/bfcl_mt/score.py score ENTRIES.jsonl RESULTS.jsonl OUT.jsonl
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker as MTC  # noqa: E402
from bfcl_eval.eval_checker.eval_runner import _evaluate_single_multi_turn_entry  # noqa: E402
from bfcl_eval.model_handler.utils import convert_to_function_call  # noqa: E402
from bfcl_eval.utils import load_ground_truth_entry  # noqa: E402
from safe_exec import Registry, execute, public_state  # noqa: E402

_BLOCK = re.compile(r"<tool_call>\n(.*?)\n</tool_call>", re.S)
REG = Registry()


def patched_exec(func_call_list, initial_config, involved_classes, model_name, test_entry_id,
                 long_context=False, is_evaL_run=False):
    key = f"{model_name}{'_eval' if is_evaL_run else ''}::{test_entry_id}"
    return execute(REG, func_call_list, initial_config, involved_classes, key, long_context)


class SafeQwenDecoder:
    """QwenFCHandler._extract_tool_calls + decode_execute without eval()."""

    @staticmethod
    def extract(result: str):
        calls = []
        for body in _BLOCK.findall(result):
            try:
                calls.append(json.loads(body))
            except Exception:  # noqa: BLE001  (official drops undecodable blocks)
                continue
        return calls

    def decode_execute(self, result, has_tool_call_tag=False):
        items = self.extract(result)
        if type(items) != list or any(type(i) != dict for i in items):  # noqa: E721
            raise ValueError("Model did not return a list of function calls")
        return convert_to_function_call([{i["name"]: i["arguments"]} for i in items])


def load_entries(p):
    return [json.loads(l) for l in open(p)]


def gt_map(entries):
    out = {}
    for v in sorted({e["variant"] for e in entries}):
        out.update({g["id"]: g["ground_truth"] for g in load_ground_truth_entry(v)})
    return out


def equivalence(entries_p, out_p):
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils as OFF
    entries, gts = load_entries(entries_p), None
    gts = gt_map(entries)
    mism, n_calls, n_turns = [], 0, 0
    for e in entries:
        REG.clear()
        for t, calls in enumerate(gts[e["id"]]):
            n_turns += 1
            n_calls += len(calls)
            r_off, i_off = OFF.execute_multi_turn_func_call(calls, e["initial_config"], e["involved_classes"],
                                                            "equiv_official", e["id"], long_context=e["long_context"])
            r_saf, i_saf = execute(REG, calls, e["initial_config"], e["involved_classes"], f"equiv::{e['id']}", e["long_context"])
            if r_off != r_saf or public_state(i_off) != public_state(i_saf):
                mism.append({"id": e["id"], "turn": t})
    # official checker, ground truth as the model's decoded answer, safe executor patched in
    MTC.execute_multi_turn_func_call = patched_exec
    rejected = []
    for e in entries:
        REG.clear()
        gt = gts[e["id"]]
        res = MTC.multi_turn_checker([[turn] if turn else [] for turn in gt], gt,
                                     {"initial_config": e["initial_config"], "involved_classes": e["involved_classes"], "id": e["id"]},
                                     e["variant"], "gt_as_model")
        if not res["valid"]:
            rejected.append({"id": e["id"], "error_type": res.get("error_type")})
    out = {"entries": len(entries), "turns": n_turns, "gt_calls": n_calls, "exec_mismatches": mism,
           "gt_as_model_rejected": rejected, "passed": not mism and not rejected, "safe_exec_stats": REG.stats}
    Path(out_p).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()}))


def score(entries_p, results_p, out_p):
    MTC.execute_multi_turn_func_call = patched_exec
    entries = {e["id"]: e for e in load_entries(entries_p)}
    gts = gt_map(list(entries.values()))
    dec = SafeQwenDecoder()
    with open(out_p, "w") as f:
        for r in map(json.loads, open(results_p)):
            e = entries[r["id"]]
            REG.clear()
            prompt_entry = {"id": e["id"], "initial_config": copy.deepcopy(e["initial_config"]),
                            "involved_classes": e["involved_classes"], "question": e["question"]}
            model_res = r["result"] if not r.get("inference_error") else "Error during inference: " + r["inference_error"]
            v = _evaluate_single_multi_turn_entry(dec, e["id"], model_res, gts[e["id"]], prompt_entry,
                                                  r["model"], e["variant"])
            f.write(json.dumps({"id": e["id"], "variant": e["variant"], "scenario": e["scenario"], "model": r["model"],
                                "valid": v["valid"], "error_type": (v.get("error") or {}).get("error_type"),
                                "force_quit": r.get("force_quit", False), "inference_error": r.get("inference_error")}) + "\n")
    print("scored", results_p, "stats", REG.stats)


if __name__ == "__main__":
    if sys.argv[1] == "equivalence":
        equivalence(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4])
