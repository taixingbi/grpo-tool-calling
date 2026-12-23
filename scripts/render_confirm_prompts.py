"""Render native-template prompts for the untouched confirmatory set (D-024): BFCL v4 simple_java,
simple_javascript, live_relevance. Rendering only -- nothing here reads ground truth or scores.

Output: data/processed/p2_confirm_prompts_native.jsonl (+ manifest entry in p2_confirm_manifest.json)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.normalize import normalize_json_schema  # noqa: E402

RAW = ROOT / "data" / "raw"
FILES = {"simple_java": RAW / "bfcl_v4_confirm" / "BFCL_v4_simple_java.json",
         "simple_javascript": RAW / "bfcl_v4_confirm" / "BFCL_v4_simple_javascript.json",
         "live_relevance": RAW / "bfcl_v4" / "BFCL_v4_live_relevance.json"}


def main() -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(RAW / "qwen25_1p5b_tokenizer"))
    out = ROOT / "data" / "processed" / "p2_confirm_prompts_native.jsonl"
    lens, n = [], 0
    with out.open("w") as f:
        for cat, p in FILES.items():
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                assert len(r["question"]) == 1, r["id"]
                tools = [{"type": "function", "function": {
                    "name": fn["name"], "description": fn.get("description", ""),
                    "parameters": normalize_json_schema(fn.get("parameters") or {"type": "object", "properties": {}})}}
                    for fn in r["function"]]
                msgs = [{"role": m["role"], "content": m["content"]} for m in r["question"][0]]
                prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
                k = len(tok(prompt, add_special_tokens=False)["input_ids"])
                lens.append(k)
                n += 1
                f.write(json.dumps({"sample_id": f"bfcl_v4-{r['id']}", "id": r["id"], "category": cat,
                                    "split": "confirm", "smoke": False, "prompt": prompt,
                                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                    "n_prompt_tokens": k}) + "\n")
    man = {"file": out.name, "rows": n, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
           "max_prompt_tokens": max(lens), "chat_template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest()}
    (ROOT / "data" / "manifests" / "derived" / "p2_confirm_prompts.json").write_text(json.dumps(man, indent=2) + "\n")
    print(man)
    return 0


if __name__ == "__main__":
    sys.exit(main())
