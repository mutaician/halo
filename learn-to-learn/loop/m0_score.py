"""Mark M0's answers with the Examiner, on the laptop, from the files modal_m0.py left on the volume.

  modal volume get l2l-halo /m0 runs/m0/remote --force     (or /m0-smoke)
  .venv/bin/python -m loop.m0_score [--smoke]
Writes runs/m0[-smoke]/results.json and answers/*.json (commit those; the remote/ copy holds the learner's
notes, which quote scraped pages, and stays git-ignored).
"""
import argparse
import json

from loop.common import Run
from loop.smoke import judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variant", default="")
    args = ap.parse_args()
    name = "m0-smoke" if args.smoke else "m0"
    remote = Run("m0").dir / "remote" / name
    inputs = Run("m0").load("inputs.json")
    sfx = f"-{args.variant}" if args.variant else ""
    run = Run(name + sfx)

    def load(f):
        p = remote / f
        return json.loads(p.read_text()) if p.exists() else None

    results = {}
    for cond in ("base", "trained"):
        A = load(f"trained_answers{sfx}.json") if cond == "trained" else \
            (load("base_answers-matched.json") or {}) if args.variant in ("c",) else load("base_answers.json")
        if not A:
            continue
        for t, splits in A.items():
            for split, preds in splits.items():
                qs = inputs["topics"][t][split][:len(preds)]
                ok = judge(run, qs, preds)
                results.setdefault(t, {})[f"{cond}_{split}"] = round(sum(ok) / len(ok), 3)
                if split == "test":
                    types = {}
                    for q, o in zip(qs, ok):
                        types.setdefault(q.get("type", "?"), []).append(o)
                    results[t][f"{cond}_by_type"] = {k: f"{sum(v)}/{len(v)}" for k, v in types.items()}
                run.save(f"answers/{t}_{cond}_{split}.json", [{"q": q["q"], "gold": q["a"], "pred": p, "ok": o}
                                                              for q, p, o in zip(qs, preds, ok)])
    rec = load(f"practice_recall{sfx}.json")
    if rec:
        for t, items in rec.items():
            ok = judge(run, [{"q": x["q"], "a": x["a"]} for x in items], [x["pred"] for x in items])
            results.setdefault(t, {})["practice_recall"] = round(sum(ok) / len(ok), 3)
    P = load("practice.json")
    if P:
        for t, ps in P.items():
            results.setdefault(t, {})["practice_pairs"] = len(ps)
    run.save("results.json", results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
