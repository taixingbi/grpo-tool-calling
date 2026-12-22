"""Render BFCL's own Qwen-FC prompts (secondary condition). Runs in .venv-bfcl.

Uses bfcl_eval.utils.load_dataset_entry (adds the language hint to function descriptions) and
QwenFCHandler._format_prompt exactly as `bfcl generate` would for a Qwen FC model.
Output JSONL: {"id", "prompt"}
"""
from __future__ import annotations

import json
import sys

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.utils import load_dataset_entry

CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple",
        "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance"]


def main() -> int:
    out = open(sys.argv[1], "w")
    n = 0
    for cat in CATS:
        for e in load_dataset_entry(cat):
            inference_data = QwenFCHandler._pre_query_processing_prompting(None, e)
            messages = list(inference_data["message"]) + list(e["question"][0])
            prompt = QwenFCHandler._format_prompt(None, messages, inference_data["function"])
            out.write(json.dumps({"id": e["id"], "prompt": prompt}) + "\n")
            n += 1
    print(f"rendered {n} official BFCL Qwen-FC prompts", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
