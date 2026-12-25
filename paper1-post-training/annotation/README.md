# Paper 1: human annotation packet (prepared, not annotated)

**Status: 0 human labels exist.** Every hard-track result and every gold-removed NO_CALL result is **provisional**.

## Building the packet

`python paper1-post-training/annotation/pt_annotation_packet.py` builds the packet from the test and confirm splits:

| Question | Track | Test items | Confirm items | Asks |
|---|---|---:|---:|---|
| H | hard | 400 | 300 | whether the rule-assigned gold is the only candidate that directly performs the request |
| N | gold-removed NO_CALL | 200 | 160 | whether any listed candidate can directly perform the request |

**Output:**
- **Local packet:** `data/processed/pt/annotation_packet.jsonl`. It contains third-party request and tool text, so it is gitignored.
- **Committed manifest:** [`packet_manifest.json`](packet_manifest.json), with item ids in priority order, counts and the sha256 of the local packet. It holds no text and no labels.

## Annotation protocol

1. **Annotators:** two independent annotators per item, blind to model outputs and to the rule label's origin.
2. **Order:** start at the top of the priority list (a seeded random order).
3. **Adjudication:** a third person resolves disagreements; report Cohen's κ.
4. **Corrections:** re-score affected items; never edit the frozen splits in place. Corrected labels become a new, separately versioned label file.

## Rules

- No result may be described as human-validated until this has happened.
- No label in this directory was produced by a human.
