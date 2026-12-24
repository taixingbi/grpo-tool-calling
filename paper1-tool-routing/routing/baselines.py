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


class SupervisedRouter:
    """Conventional two-stage supervised reference (trained on the training split, seen tools only; NOT zero-shot):
      ranker      logistic regression P(gold | request, candidate) over per-candidate lexical (+ embedding) features
      call gate   logistic regression P(a tool should be called | request, candidate set) over item-level features
                  (best / second-best ranker score, BM25 and embedding maxima, K)
    Route: NO_CALL if P(call) < tau (tau tuned on dev), else the top-ranked candidate. Plain numpy gradient descent."""
    name = "supervised_lr"

    def __init__(self, bm25: BM25Router, emb: EmbeddingRouter | None = None):
        self.bm25, self.embr = bm25, emb
        self.kw = KeywordRouter()
        self.tau = 0.5

    def feats(self, ex):
        b = self.bm25.scores(ex)
        k = self.kw.scores(ex)
        e = self.embr.scores(ex) if self.embr else [0.0] * len(b)
        q = set(tokens(ex["request"]))
        bmax, emax = max(b), max(e)
        border = np.argsort(-np.array(b))
        rank = {int(i): r for r, i in enumerate(border)}
        F = []
        for i, c in enumerate(ex["candidates"]):
            nt = set(tokens(c["name"]))
            F.append([1.0, b[i], b[i] - bmax, k[i], len(q & nt) / (len(nt) or 1), e[i], e[i] - emax, 1.0 / (1 + rank[i])])
        return np.array(F, dtype=float), b, e

    @staticmethod
    def _lr(X, y, epochs=400, lr=0.3, l2=1e-3, balanced=True):
        mu, sd = X.mean(0), X.std(0) + 1e-9
        mu[0], sd[0] = 0.0, 1.0
        Xn = (X - mu) / sd
        w = np.zeros(X.shape[1])
        pos = y.mean()
        sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)) if balanced else np.ones_like(y)
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-np.clip(Xn @ w, -30, 30)))
            w -= lr * (Xn.T @ ((p - y) * sw) / len(y) + l2 * w)
        return w, mu, sd

    def _rank_scores(self, F):
        return 1 / (1 + np.exp(-np.clip(((F - self.mu) / self.sd) @ self.w, -30, 30)))

    def _gate_feats(self, ex, F, b, e):
        r = np.sort(self._rank_scores(F))[::-1]
        r2 = r[1] if len(r) > 1 else 0.0
        bs = sorted(b, reverse=True)
        es = sorted(e, reverse=True)
        return [1.0, r[0], r[0] - r2, bs[0], bs[0] - (bs[1] if len(bs) > 1 else 0.0), es[0], es[0] - (es[1] if len(es) > 1 else 0.0),
                math.log(len(b))]

    def fit(self, train):
        X, y, items = [], [], []
        for ex in train:
            F, b, e = self.feats(ex)
            items.append((ex, F, b, e))
            if ex["label"] != "tool":
                continue
            for i, c in enumerate(ex["candidates"]):
                X.append(F[i])
                y.append(1.0 if c["tool_id"] in ex["gold"] else 0.0)
        self.w, self.mu, self.sd = self._lr(np.array(X), np.array(y))
        G = np.array([self._gate_feats(ex, F, b, e) for ex, F, b, e in items])
        gy = np.array([1.0 if ex["label"] == "tool" else 0.0 for ex, *_ in items])
        self.gw, self.gmu, self.gsd = self._lr(G, gy)
        return self

    def p_call(self, ex):
        F, b, e = self.feats(ex)
        g = (np.array(self._gate_feats(ex, F, b, e)) - self.gmu) / self.gsd
        return float(1 / (1 + np.exp(-np.clip(g @ self.gw, -30, 30)))), F

    def route_ex(self, ex):
        pc, F = self.p_call(ex)
        if pc < self.tau:
            return NO_CALL
        return ex["candidates"][int(np.argmax(self._rank_scores(F)))]["tool_id"]

    def tune(self, dev):
        S = []
        for ex in dev:
            pc, F = self.p_call(ex)
            S.append((ex, pc, ex["candidates"][int(np.argmax(self._rank_scores(F)))]["tool_id"]))
        best = (-1, 0.5)
        for t in sorted({round(x[1], 4) for x in S}) + [1.01]:
            ok = sum(((top if pc >= t else NO_CALL) in ex["gold"]) for ex, pc, top in S)
            if ok > best[0]:
                best = (ok, t)
        self.tau = best[1]
        return self.tau
