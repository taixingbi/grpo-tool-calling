"""Non-LLM routers. Each scores every candidate; the top candidate is returned unless its score is below a NO_CALL
threshold (tuned on dev only). All routers see only the request and the candidates' names and descriptions; Tool IDs
are random strings and carry no information.

  RandomRouter      uniform over candidates + NO_CALL (and a prior-matched variant)
  KeywordRouter     count of request content words present in the tool name/description
  BM25Router        BM25 with document frequencies from the (non-reserved) tool registry
  EmbeddingRouter   cosine similarity of precomputed embeddings (request vs "name: description")
  SupervisedRouter  pairwise logistic regression over lexical + embedding features, trained on the training split
                    (seen tools only); a conventional supervised reference, NOT zero-shot
"""
from __future__ import annotations

import math
import random

import numpy as np

from .core import NO_CALL, BM25, tokens


def tool_text(c):
    return f"{c['name']}: {c['description']}"


class ScoreRouter:
    name = "score"
    tau = 0.0

    def scores(self, ex) -> list[float]:
        raise NotImplementedError

    def route_ex(self, ex):
        sc = self.scores(ex)
        if not sc:
            return NO_CALL
        i = int(np.argmax(sc))
        return ex["candidates"][i]["tool_id"] if sc[i] >= self.tau else NO_CALL

    def tune(self, dev, grid=None):
        """Choose the NO_CALL threshold maximising joint accuracy on dev (ties -> smaller threshold)."""
        S = [(ex, self.scores(ex)) for ex in dev]
        vals = sorted({round(max(s), 6) for _, s in S if s})
        grid = grid or ([-1e9] + vals)
        best = (-1, None)
        for t in grid:
            ok = 0
            for ex, s in S:
                if not s:
                    pred = NO_CALL
                else:
                    i = int(np.argmax(s))
                    pred = ex["candidates"][i]["tool_id"] if s[i] >= t else NO_CALL
                ok += (pred in ex["gold"])
            if ok > best[0]:
                best = (ok, t)
        self.tau = best[1]
        return self.tau


class RandomRouter:
    def __init__(self, seed=0, p_no_call=None):
        self.rng = random.Random(seed)
        self.p = p_no_call
        self.name = "random_uniform" if p_no_call is None else "random_prior"

    def route_ex(self, ex):
        c = ex["candidates"]
        if self.p is None:
            k = self.rng.randrange(len(c) + 1)
            return NO_CALL if k == len(c) else c[k]["tool_id"]
        return NO_CALL if self.rng.random() < self.p else self.rng.choice(c)["tool_id"]


class KeywordRouter(ScoreRouter):
    name = "keyword"

    def scores(self, ex):
        q = set(tokens(ex["request"]))
        return [len(q & set(tokens(tool_text(c)))) for c in ex["candidates"]]


class BM25Router(ScoreRouter):
    name = "bm25"

    def __init__(self, registry_texts: list[str]):
        self.bm = BM25([tokens(t) for t in registry_texts])

    def scores(self, ex):
        q = tokens(ex["request"])
        out = []
        for c in ex["candidates"]:
            d = tokens(tool_text(c))
            tf = {}
            for w in d:
                tf[w] = tf.get(w, 0) + 1
            s = 0.0
            for w in set(q):
                f = tf.get(w)
                if f:
                    idf = self.bm.idf.get(w, math.log(1 + self.bm.N))
                    s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(d) / self.bm.avg))
            out.append(s)
        return out


class EmbeddingRouter(ScoreRouter):
    name = "embedding"

    def __init__(self, emb: dict):
        self.emb = emb      # text -> unit vector (np.ndarray)

    def scores(self, ex):
        q = self.emb[ex["request"]]
        return [float(q @ self.emb[tool_text(c)]) for c in ex["candidates"]]


class SupervisedRouter(ScoreRouter):
    """Pairwise logistic regression: P(candidate is the gold | request, candidate) from features; NO_CALL if the best
    candidate's probability is below tau. Trained with plain gradient descent (numpy)."""
    name = "supervised_lr"

    def __init__(self, bm25: BM25Router, emb: EmbeddingRouter | None = None):
        self.bm25, self.embr = bm25, emb
        self.kw = KeywordRouter()
        self.w = None

    def feats(self, ex):
        b = self.bm25.scores(ex)
        k = self.kw.scores(ex)
        e = self.embr.scores(ex) if self.embr else [0.0] * len(b)
        q = set(tokens(ex["request"]))
        F = []
        bmax, emax = max(b) if b else 0, max(e) if e else 0
        border = np.argsort(-np.array(b)) if b else []
        rank = {int(i): r for r, i in enumerate(border)}
        for i, c in enumerate(ex["candidates"]):
            nt = set(tokens(c["name"]))
            F.append([1.0, b[i], b[i] - bmax, k[i], len(q & nt) / (len(nt) or 1), e[i], e[i] - emax, 1.0 / (1 + rank[i]),
                      math.log(len(ex["candidates"]))])
        return np.array(F, dtype=float)

    def fit(self, train, epochs=300, lr=0.5, l2=1e-3):
        X, y = [], []
        for ex in train:
            F = self.feats(ex)
            for i, c in enumerate(ex["candidates"]):
                X.append(F[i])
                y.append(1.0 if c["tool_id"] in ex["gold"] else 0.0)
        X, y = np.array(X), np.array(y)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.mu[0], self.sd[0] = 0.0, 1.0
        Xn = (X - self.mu) / self.sd
        w = np.zeros(X.shape[1])
        pos = y.mean()
        sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-Xn @ w))
            g = Xn.T @ ((p - y) * sw) / len(y) + l2 * w
            w -= lr * g
        self.w = w
        return self

    def scores(self, ex):
        F = (self.feats(ex) - self.mu) / self.sd
        return list(1 / (1 + np.exp(-F @ self.w)))
