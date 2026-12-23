"""Execution-verified demonstrations for the Execution-SFT intervention (arm E), from the demo pool
(train templates only; never dev/holdout tasks, validators or oracles). Each demo is the oracle trajectory
executed in a fresh ToolEnv, rendered exactly as rollouts are (system prompt, user prompt, raw
<tool_call> assistant turns, real tool observations, final answer) and kept only if the environment
validates it. Tokenized with assistant-only masking over every assistant turn (src/training/masking.py).
Writes data/processed/p4/execsft_{train,val}.jsonl.gz + data/manifests/derived/p4_execsft.json"""
import collections
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.environment.env import TaskStore, ToolEnv  # noqa: E402
from src.environment.rollout import SYSTEM_PROMPT  # noqa: E402
from src.training.masking import build_example  # noqa: E402

MAX_LEN = 8192


def demo(store, t):
    env = ToolEnv(store)
    pub = env.reset(t["task_id"], 0)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": pub["prompt"]}]
    o = t["hidden"]["oracle"]
    for s in o["steps"]:
        msgs.append({"role": "assistant", "content": "<tool_call>\n" + json.dumps({"name": s["tool"], "arguments": s["arguments"]}) + "\n</tool_call>"})
        msgs.append({"role": "tool", "content": json.dumps(env.execute_tool(s["tool"], s["arguments"]), ensure_ascii=False)})
    msgs.append({"role": "assistant", "content": o["answer"]})
    env.terminate(o["answer"], "final_answer")
    return msgs, env.get_available_tools(), env.validate_task()["success"]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    tasks = [json.loads(l) for l in open(ROOT / "data/processed/p4/demo_pool.jsonl")]
    store = TaskStore(tasks)
    rows, failed = [], []
    for t in tasks:
        msgs, tools, ok = demo(store, t)
        if not ok:
            failed.append(t["task_id"])
            continue
        ex = build_example(tok, msgs, tools, max_len=MAX_LEN, supervise="all")
        rows.append({"sample_id": t["task_id"], "family": t["family"], "input_ids": ex.input_ids, "labels": ex.labels,
                     "n_tokens": len(ex.input_ids), "n_supervised": sum(l != -100 for l in ex.labels),
                     "n_assistant_turns": sum(m["role"] == "assistant" for m in msgs)})
    rng = random.Random(4202)
    rng.shuffle(rows)
    val, train = rows[:18], rows[18:]
    out = ROOT / "data/processed/p4"
    shas = {}
    for name, rs in (("execsft_train", train), ("execsft_val", val)):
        p = out / f"{name}.jsonl.gz"
        with gzip.open(p, "wt") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        shas[name] = hashlib.sha256(gzip.open(p, "rb").read()).hexdigest()
    # the SFT trainer reads every val_*.jsonl.gz in --val-dir
    vd = out / "execsft_valdir"
    vd.mkdir(exist_ok=True)
    (vd / "val_execsft.jsonl.gz").write_bytes((out / "execsft_val.jsonl.gz").read_bytes())
    man = {"source": "data/processed/p4/demo_pool.jsonl (train templates, gen seed 4201)", "demos_valid": len(rows), "failed_validation": failed,
           "train": len(train), "val": len(val), "content_sha256": shas, "max_tokens": max(r["n_tokens"] for r in rows),
           "mean_tokens": round(sum(r["n_tokens"] for r in rows) / len(rows), 1),
           "mean_supervised_tokens": round(sum(r["n_supervised"] for r in rows) / len(rows), 1),
           "by_family_train": dict(sorted(collections.Counter(r["family"] for r in train).items())),
           "multi_turn_demos": sum(r["n_assistant_turns"] > 2 for r in rows)}
    (ROOT / "data/manifests/derived/p4_execsft.json").write_text(json.dumps(man, indent=2) + "\n")
    print({k: v for k, v in man.items() if k != "by_family_train"})
    print(man["by_family_train"])


if __name__ == "__main__":
    main()
