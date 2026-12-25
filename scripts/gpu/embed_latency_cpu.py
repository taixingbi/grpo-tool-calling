"""Single-query bge-m3 latency on CPU (no GPU: run with CUDA_VISIBLE_DEVICES=""), for the embedding-retrieval pipelines.
  CUDA_VISIBLE_DEVICES="" .venv-gpu/bin/python scripts/gpu/embed_latency_cpu.py IN.jsonl N THREADS"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

src, n, th = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(th)
texts = [json.loads(l)["text"] for l in open(src)][:n]
tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", local_files_only=True)
model = AutoModel.from_pretrained("BAAI/bge-m3", local_files_only=True).eval()
lat = []
with torch.no_grad():
    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        b = tok([t], truncation=True, max_length=512, return_tensors="pt")
        model(**b).last_hidden_state[:, 0]
        if i >= 3:                      # skip warm-up
            lat.append(time.perf_counter() - t0)
print(json.dumps({"n": len(lat), "threads": th, "p50_ms": round(1000 * float(np.percentile(lat, 50)), 1),
                  "p95_ms": round(1000 * float(np.percentile(lat, 95)), 1), "p99_ms": round(1000 * float(np.percentile(lat, 99)), 1),
                  "mean_ms": round(1000 * float(np.mean(lat)), 1)}))
