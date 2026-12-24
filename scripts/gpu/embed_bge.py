"""Embed texts with the locally cached BAAI/bge-m3 (dense CLS embedding, L2-normalised). Offline; no download.
  .venv-gpu/bin/python scripts/gpu/embed_bge.py IN.jsonl OUT.npz"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

src, dst = sys.argv[1], sys.argv[2]
texts = [json.loads(l)["text"] for l in open(src)]
tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", local_files_only=True)
model = AutoModel.from_pretrained("BAAI/bge-m3", local_files_only=True, torch_dtype=torch.float16).cuda().eval()
order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
t0 = time.time()
with torch.no_grad():
    for s in range(0, len(order), 128):
        idx = order[s:s + 128]
        b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        h = model(**b).last_hidden_state[:, 0]
        h = torch.nn.functional.normalize(h.float(), dim=-1)
        out[idx] = h.cpu().numpy().astype(np.float16)
np.savez(dst, vectors=out, texts=np.array(json.dumps(texts)))
print(json.dumps({"n": len(texts), "dim": int(out.shape[1]), "seconds": round(time.time() - t0, 1),
                  "gpu_max_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}))
