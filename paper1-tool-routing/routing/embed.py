"""Embedding cache: texts are embedded on the GPU node (BAAI/bge-m3, already cached there; dense CLS vector,
L2-normalised, max 512 tokens) by scripts/gpu/embed_bge.py; vectors are loaded here as {text: np.ndarray}."""
from __future__ import annotations

import json

import numpy as np


def tool_text(c):
    return f"{c['name']}: {c['description']}"


def export_texts(bench_files, registry_file, out_path):
    texts = set()
    for f in bench_files:
        for l in open(f):
            ex = json.loads(l)
            texts.add(ex["request"])
            for c in ex["candidates"]:
                texts.add(tool_text(c))
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from p1b_build import tool_group
    for l in open(registry_file):
        t = json.loads(l)
        if tool_group(t["name"]) != "paper2":   # reserved tools are never embedded or evaluated in Paper 1
            texts.add(tool_text(t))
    texts = sorted(texts)
    with open(out_path, "w") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")
    return len(texts)


def load_embeddings(npz_path):
    d = np.load(npz_path, allow_pickle=False)
    texts = json.loads(str(d["texts"]))
    V = d["vectors"].astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    return dict(zip(texts, V))
