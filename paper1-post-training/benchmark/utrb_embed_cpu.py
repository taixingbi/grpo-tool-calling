"""Paper 1 UTRB (D-094): bge-m3 embeddings of the N2 dev / eval requests (and any candidate text without one), on CPU.

  <venv with torch + transformers>/bin/python paper1-post-training/benchmark/utrb_embed_cpu.py
Same model and method as scripts/gpu/embed_bge.py (BAAI/bge-m3 from the local HF cache, local_files_only; dense CLS
embedding, L2-normalised, max length 512). Differences, recorded in the manifest: CPU float32 forward (the stored tool
embeddings were computed on GPU in float16); vectors are stored as float16 like the originals.
-> data/processed/pt/utrb/utrb_embeddings.npz (gitignored), paper1-post-training/benchmark/manifests/utrb_embeddings.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", default=["data/processed/pt/n2/dev.jsonl", "data/processed/pt/n2/eval.jsonl"])
    ap.add_argument("--name", default="utrb_embeddings")
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    from huggingface_hub import scan_cache_dir
    have = set()
    for f in ("data/processed/paper1/embeddings.npz", "data/processed/pt/n2_embeddings.npz", "data/processed/paper1/p1e_embeddings.npz",
              "data/processed/pt/utrb/utrb_embeddings.npz"):
        if a.name == "utrb_embeddings" and f.endswith("utrb_embeddings.npz"):
            continue
        have |= set(json.loads(str(np.load(ROOT / f)["texts"])))
    need = []
    for f in a.items:
        for l in open(ROOT / f):
            e = json.loads(l)
            need.append(e["request"])
            need += [f"{c['name']}: {c['description']}" for c in e["candidates"]]
    texts = sorted({t for t in need if t not in have})
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", local_files_only=True)
    model = AutoModel.from_pretrained("BAAI/bge-m3", local_files_only=True, torch_dtype=torch.float32).eval()
    rev = next((r.commit_hash for repo in scan_cache_dir().repos if repo.repo_id == "BAAI/bge-m3" for r in repo.revisions), None)
    torch.set_num_threads(8)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]
            b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=512, return_tensors="pt")
            h = torch.nn.functional.normalize(model(**b).last_hidden_state[:, 0].float(), dim=-1)
            out[idx] = h.numpy().astype(np.float16)
    dst = ROOT / "data/processed/pt/utrb"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / f"{a.name}.npz", vectors=out, texts=np.array(json.dumps(texts)))
    import hashlib
    man = {"decision": "D-094", "model": "BAAI/bge-m3", "cache_revision": rev, "pooling": "CLS, L2-normalised", "max_length": 512,
           "device": "cpu float32 -> stored float16 (originals: GPU float16)", "texts": len(texts), "seconds": round(time.time() - t0, 1),
           "file": f"data/processed/pt/utrb/{a.name}.npz (gitignored)", "items": a.items,
           "sha256": hashlib.sha256((dst / f"{a.name}.npz").read_bytes()).hexdigest(),
           "torch": torch.__version__}
    (ROOT / f"paper1-post-training/benchmark/manifests/{a.name}.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
