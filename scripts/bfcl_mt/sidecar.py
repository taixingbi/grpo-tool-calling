"""BFCL multi-turn execution sidecar (runs in .venv-bfcl as its own process, so model-driven
execution is isolated from the rollout driver). JSON lines on stdin/stdout:
  {"op": "init", "key": K, "initial_config": {...}, "involved_classes": [...], "long_context": bool}
  {"op": "exec", "key": K, "calls": ["f(a=1)", ...]}        -> {"results": [...]}
  {"op": "drop", "key": K}
  {"op": "stats"}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safe_exec import Registry, execute  # noqa: E402


def main():
    reg = Registry()
    entries = {}
    out = sys.stdout
    for line in sys.stdin:
        msg = json.loads(line)
        try:
            op = msg["op"]
            if op == "init":
                entries[msg["key"]] = msg
                execute(reg, [], msg["initial_config"], msg["involved_classes"], msg["key"], msg["long_context"])
                resp = {"ok": True}
            elif op == "exec":
                e = entries[msg["key"]]
                res, _ = execute(reg, msg["calls"], e["initial_config"], e["involved_classes"], msg["key"], e["long_context"])
                resp = {"ok": True, "results": res}
            elif op == "drop":
                entries.pop(msg["key"], None)
                for k in [k for k in reg.instances if k.startswith(msg["key"] + "::")]:
                    del reg.instances[k]
                resp = {"ok": True}
            elif op == "stats":
                resp = {"ok": True, "stats": reg.stats, "live_instances": len(reg.instances)}
            else:
                resp = {"ok": False, "error": f"unknown op {op}"}
        except Exception as ex:  # noqa: BLE001
            resp = {"ok": False, "error": repr(ex)[:500]}
        out.write(json.dumps(resp) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
