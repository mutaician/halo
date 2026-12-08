"""Rescore every saved run on the vetted exam (new facts that other sources confirm), next to the full exam.

Answers are already marked, so this only filters by question: no model or API call.
  .venv/bin/python -m loop.rescore      -> runs/vet/rescore.json and a table on stdout
"""
import json
from pathlib import Path

from loop.common import HALO, Run

TOPICS = ["riemann", "worldcup", "nobelmed"]


def main():
    vet = Run("vet")
    vetted = {t: {r["q"] for r in vet.load(f"{t}.json") if r["vetted"]} for t in TOPICS}
    total = {t: len(vet.load(f"{t}.json")) for t in TOPICS}
    out = {}
    for f in sorted((HALO / "runs").glob("*/answers/*.json")):
        run, cond = f.parent.parent.name, f.stem
        topic = next((t for t in TOPICS if t in run or cond.startswith(t)), None)
        if topic is None or "_old" in cond or run.startswith("smoke"):
            continue
        rows = json.loads(f.read_text())
        if not rows or "ok" not in rows[0]:   # e.g. tinker-parity answers, which hold two marks per row
            continue
        keep = [r for r in rows if r["q"] in vetted[topic]]
        if not keep:
            continue
        out.setdefault(topic, {})[f"{run}/{cond}"] = {
            "full": round(sum(r["ok"] for r in rows) / len(rows), 3), "n_full": len(rows),
            "vetted": round(sum(r["ok"] for r in keep) / len(keep), 3), "n_vetted": len(keep)}
    vet.save("rescore.json", out)
    for t in TOPICS:
        print(f"\n== {t}: {len(vetted[t])} of {total[t]} test questions vetted")
        for k, v in sorted(out.get(t, {}).items()):
            print(f"  {k:45s} full {v['full']:.3f} (n={v['n_full']:3d})   vetted {v['vetted']:.3f} (n={v['n_vetted']})")


if __name__ == "__main__":
    main()
