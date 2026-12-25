"""Paper 1 / PT-R1 (D-078): human-annotation packet for provisional labels (CPU). NO annotations are created here.

  python paper1-post-training/annotation/pt_annotation_packet.py
Selects every item whose label is provisional or rule-derived in test and confirm:
  hard track (lexically competitive distractors; gold kept by rule)   -> question H: is the gold the only tool that
                                                                         directly performs the request?
  NO_CALL by checked gold removal (could_satisfy rule)                -> question N: can any listed tool directly
                                                                         perform the request?
Writes the full packet with request / candidate text to data/processed/pt/annotation_packet.jsonl (gitignored: it
contains third-party dataset text) and the committed manifest paper1-post-training/annotation/packet_manifest.json
(item ids, tracks, priority order, sha256 of the local packet; no text, no labels). The empty answer fields stay empty
until real annotators fill them; results stay PROVISIONAL until then.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PT = ROOT / "data/processed/pt"


def main() -> int:
    out = []
    for s in ("test", "confirm"):
        for e in map(json.loads, open(PT / f"{s}.jsonl")):
            kind = "H" if e["track"] == "hard" else ("N" if e.get("subtype") == "nc_removed" else None)
            if kind is None:
                continue
            out.append({"item_id": e["id"], "split": s, "question": kind, "request": e["request"],
                        "candidates": [{"tool_id": c["tool_id"], "name": c["name"], "description": c["description"]} for c in e["candidates"]],
                        "rule_label": e["gold"], "annotator_1": None, "annotator_2": None, "adjudicated": None, "notes": None})
    rng = random.Random(61001)
    pri = list(range(len(out)))
    rng.shuffle(pri)
    order = sorted(range(len(out)), key=lambda i: pri[i])
    with open(PT / "annotation_packet.jsonl", "w") as f:
        for i in order:
            f.write(json.dumps(out[i]) + "\n")
    man = {"decision": "D-078", "status": "PREPARED, NOT ANNOTATED (0 human labels)",
           "questions": {"H": "Hard track: is the rule-assigned gold tool the only candidate that can directly perform the request? (yes / no: name the other tool / no tool fits)",
                         "N": "Gold-removed NO_CALL: can any listed candidate directly perform the request? (no -> NO_CALL confirmed / yes: name it)"},
           "protocol": "two independent annotators per item, blind to model outputs; disagreements adjudicated by a third; report Cohen's kappa; "
                       "priority order = the file order (seeded shuffle 61001), annotate from the top",
           "counts": {f"{s}:{q}": sum(r["split"] == s and r["question"] == q for r in out) for s in ("test", "confirm") for q in ("H", "N")},
           "item_ids_in_priority_order": [out[i]["item_id"] for i in order],
           "local_packet_sha256": hashlib.sha256((PT / "annotation_packet.jsonl").read_bytes()).hexdigest()}
    (ROOT / "paper1-post-training/annotation/packet_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(man["counts"], man["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
