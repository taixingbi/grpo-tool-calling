"""Export BFCL v4 multi-turn entries (4 variants x 200 scenarios) with function docs populated by
the official loader. Runs in .venv-bfcl. Evaluation only: these tasks are never training data.
Usage: .venv-bfcl/bin/python -I scripts/bfcl_mt/export_entries.py OUT.jsonl
"""
import hashlib
import json
import sys

from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

VARIANTS = ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"]


def main():
    out = open(sys.argv[1], "w")
    n = 0
    for v in VARIANTS:
        es = load_dataset_entry(v, include_prereq=False, include_language_specific_hint=False)
        gts = {g["id"]: g for g in load_ground_truth_entry(v)}
        for e in es:
            assert e["id"] in gts
            out.write(json.dumps({"id": e["id"], "variant": v, "scenario": int(e["id"].rsplit("_", 1)[1]),
                                  "question": e["question"], "function": e["function"],
                                  "missed_function": e.get("missed_function", {}), "initial_config": e["initial_config"],
                                  "involved_classes": e["involved_classes"],
                                  "long_context": "long_context" in v}) + "\n")
            n += 1
    out.close()
    print(n, hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
