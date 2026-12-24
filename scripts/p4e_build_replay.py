"""P4E-B round 2 (D-053): balanced mix20 + replay of Phase 2 SFT training rows (already tokenized, same masking).
  mix20r: mix20 train (570) + 380 rows sampled from E2's own Phase 2 mixture (data/processed/p2/mix/E2.train,
          4,750 xLAM + 250 When2Call; natural ~95/5 mix)
  mix20w: mix20 train (570) + 266 xLAM rows (from E2.train) + 114 When2Call rows (from E4.train's When2Call rows)
All rows are Phase 2 TRAINING data (xLAM-60k / When2Call train splits); no BFCL evaluation item or answer.
Writes data/processed/p4e/mix20{r,w}_train.jsonl.gz, valdir_replay/ (env val + P2 xLAM/When2Call val) and
data/manifests/derived/p4e_replay.json"""
import gzip
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "data/processed/p2/mix"
OUT = ROOT / "data/processed/p4e"
SEED = 5301
N_REPLAY = 380


def read(p):
    return [json.loads(l) for l in gzip.open(p, "rt")]


def write(p, rows):
    with gzip.open(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return hashlib.sha256(gzip.open(p, "rb").read()).hexdigest()


def main():
    rng = random.Random(SEED)
    env = read(OUT / "mix20_train.jsonl.gz")
    e2 = read(P2 / "E2.train.jsonl.gz")
    e4 = read(P2 / "E4.train.jsonl.gz")
    xlam = [r for r in e2 if r["sample_id"].startswith("xlam60k")]
    w2c = [r for r in e4 if r["sample_id"].startswith("when2call")]
    keep = lambda r: {k: r[k] for k in ("sample_id", "input_ids", "labels")} | {"family": "p2_replay:" + r["sample_id"].split("-")[0].split(":")[0]}
    rep_r = [keep(r) for r in rng.sample(e2, N_REPLAY)]
    n_w = round(0.3 * N_REPLAY)
    rep_w = [keep(r) for r in rng.sample(xlam, N_REPLAY - n_w) + rng.sample(w2c, n_w)]
    man = {"seed": SEED, "env_rows": len(env), "replay_rows": N_REPLAY, "mixtures": {}}
    for name, rep in (("mix20r", rep_r), ("mix20w", rep_w)):
        rows = env + rep
        rng.shuffle(rows)
        sha = write(OUT / f"{name}_train.jsonl.gz", rows)
        man["mixtures"][name] = {"n": len(rows), "sha256": sha,
                                 "replay_when2call": sum(r["sample_id"].startswith("when2call") for r in rep),
                                 "replay_xlam": sum(r["sample_id"].startswith("xlam60k") for r in rep),
                                 "replay_tokens": sum(len(r["input_ids"]) for r in rep), "env_tokens": sum(len(r["input_ids"]) for r in env)}
    vd = OUT / "valdir_replay"
    vd.mkdir(exist_ok=True)
    (vd / "val_mix20.jsonl.gz").write_bytes((OUT / "valdir_mix20/val_mix20.jsonl.gz").read_bytes())
    for v in ("val_xlam", "val_when2call"):
        rows = read(P2 / f"{v}.jsonl.gz")[:60]
        write(vd / f"{v}.jsonl.gz", rows)
    (ROOT / "data/manifests/derived/p4e_replay.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
