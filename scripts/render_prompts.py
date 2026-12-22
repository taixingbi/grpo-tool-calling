"""Render Phase 1 prompts for both prompt conditions and write hashed prompt files.

  native : Qwen2.5-1.5B-Instruct's own chat template (tokenizer_config @ 989aa79) with the
           canonical (JSON-Schema-normalized) tools, add_generation_prompt=True. PRIMARY.
           Identical to the format SFT will train on.
  bfcl   : BFCL's official Qwen-FC prompt (raw BFCL function docs + language hint, no default
           system prompt), rendered by scripts/render_bfcl_official_prompts.py. SECONDARY,
           for leaderboard comparability.

Output: data/processed/p1_prompts_{native,bfcl}.jsonl rows
  {"sample_id", "id", "category", "split", "prompt", "prompt_sha256", "n_prompt_tokens"}
and data/processed/p1_prompts_manifest.json (file hashes, template hash, max lengths).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import load_bfcl  # noqa: E402

PROC = ROOT / "data" / "processed"
TOK_DIR = ROOT / "data" / "raw" / "qwen25_1p5b_tokenizer"


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def main() -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR))
    splits = json.loads((ROOT / "data/splits/bfcl_v4_p1_splits.json").read_text())
    split_of = {sid: "holdout" for sid in splits["splits"]["holdout"]}
    split_of.update({sid: "dev" for sid in splits["splits"]["dev"]})
    smoke = set(splits["splits"]["smoke"])
    samples = load_bfcl()[0]
    PROC.mkdir(parents=True, exist_ok=True)

    official_raw = PROC / "p1_prompts_bfcl_raw.jsonl"
    subprocess.run([str(ROOT / ".venv-bfcl/bin/python"), "-I",
                    str(ROOT / "scripts/render_bfcl_official_prompts.py"), str(official_raw)], check=True)
    official = {r["id"]: r["prompt"] for r in map(json.loads, official_raw.read_text().splitlines())}

    manifest = {"tokenizer_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                "chat_template_sha256": h(tok.chat_template), "split_hash": splits["split_hash"],
                "files": {}}
    for style in ("native", "bfcl"):
        path = PROC / f"p1_prompts_{style}.jsonl"
        lens = []
        with path.open("w") as f:
            for s in samples:
                if style == "native":
                    prompt = tok.apply_chat_template(
                        s["messages"], tools=[{"type": "function", "function": t} for t in s["tools"]] or None,
                        add_generation_prompt=True, tokenize=False)
                else:
                    prompt = official[s["metadata"]["original_id"]]
                n = len(tok(prompt, add_special_tokens=False)["input_ids"])
                lens.append(n)
                f.write(json.dumps({"sample_id": s["sample_id"], "id": s["metadata"]["original_id"],
                                    "category": s["metadata"]["category"], "split": split_of[s["sample_id"]],
                                    "smoke": s["sample_id"] in smoke, "prompt": prompt,
                                    "prompt_sha256": h(prompt), "n_prompt_tokens": n}) + "\n")
        manifest["files"][path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                        "rows": len(lens), "max_prompt_tokens": max(lens),
                                        "mean_prompt_tokens": round(sum(lens) / len(lens), 1)}
        print(style, manifest["files"][path.name])
    (PROC / "p1_prompts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
