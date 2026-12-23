"""Minimal OpenAI-compatible /v1/completions client (stdlib only) for the Phase 3 drivers.

Raw prompts are rendered locally with the pinned tokenizer, so the server applies no chat
template. Greedy decoding mirrors D-014 (temperature 0, top_p 1, top_k -1, repetition_penalty 1).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    finish_reason: str
    n_prompt_tokens: int
    n_output_tokens: int
    latency_s: float


class CompletionClient:
    def __init__(self, base_url: str, model: str, max_tokens: int = 1024, temperature: float = 0.0,
                 top_p: float = 1.0, timeout_s: float = 600, retries: int = 3):
        self.url = base_url.rstrip("/") + "/v1/completions"
        self.model, self.max_tokens, self.temperature, self.top_p = model, max_tokens, temperature, top_p
        self.timeout_s, self.retries = timeout_s, retries

    def complete(self, prompt: str, seed: int = 42, max_tokens: int | None = None) -> Completion:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens or self.max_tokens,
                "temperature": self.temperature, "top_p": self.top_p, "top_k": -1, "repetition_penalty": 1.0,
                "seed": seed, "n": 1}
        data = json.dumps(body).encode()
        last = None
        for attempt in range(self.retries):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    out = json.loads(r.read())
                ch = out["choices"][0]
                return Completion(ch["text"], ch.get("finish_reason") or "", out["usage"]["prompt_tokens"],
                                  out["usage"]["completion_tokens"], time.perf_counter() - t0)
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:500]
                if e.code == 400:  # e.g. prompt longer than the context window: not retryable
                    return Completion("", f"error:400:{msg}", 0, 0, time.perf_counter() - t0)
                last = f"HTTP {e.code}: {msg}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = repr(e)
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"completion failed after {self.retries} attempts: {last}")

    def models(self) -> list[str]:
        with urllib.request.urlopen(self.url.replace("/v1/completions", "/v1/models"), timeout=10) as r:
            return [m["id"] for m in json.loads(r.read())["data"]]
