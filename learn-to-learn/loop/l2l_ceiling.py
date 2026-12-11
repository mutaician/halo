"""Ceiling test: at L3's budget, the hand recipe, SFT r1/r2 and GRPO all reach ~25%. Is that the student setup's
ceiling for this much material? Train students on TWICE the per-page budget (two samples per page) for the recipe
and r1, everything else as in L3. If both rise well above 25%, the budget was the limit.

  modal run --detach modal_m0.py::gen_main --policy r1 --prompts runs/l2l-eval/prompts.json --name eval-r1b
  .venv/bin/python -m loop.l2l_ceiling jobs
  modal run --detach modal_m0.py::students_main --jobs runs/l2l-eval/jobs-2x.json
  .venv/bin/python -m loop.l2l_ceiling score
"""
import json
import sys

from loop.l2l import BUDGET_CHARS, parse_examples, with_replay
from loop.l2l_eval import EXAM, RECIPE, RUN, cap, per_page, size
from loop.l2l_topics import ANSWER_SYS
from loop.smoke import judge
from loop.tinker_gen import Tinker

CONDS = ["recipe", "r1"]


def jobs():
    ts, per, pages, limit = per_page()
    keys = [tuple(k) for k in RUN.load("prompt_keys.json")]
    T = Tinker(RUN)
    second = {"recipe": {}, "r1": {}}
    for t in ts:
        texts = [p["markdown"] for p in t["pages"]]
        rec = T.think([RECIPE.format(words=BUDGET_CHARS // 6, page=p) for p in texts], max_new=1100, think=400,
                      temperature=1.0, salt="|eval-recipe-b")
        for i, x in enumerate(rec):
            second["recipe"][(t["topic"], i)] = parse_examples(x)[1]
    gen = json.loads((RUN.dir / "remote" / "eval-r1b.json").read_text())[0]
    keep = {t["topic"] for t in ts}
    second["r1"] = {k: parse_examples(x)[1] for k, x in zip(keys, gen) if k[0] in keep}
    exams = EXAM.load("exams.json")
    exam = {t["topic"]: [{"q": r["q"], "a": r["a"]} for r in exams[t["topic"]] if r["vetted"]] for t in ts}
    out, used = [], {}
    for c in CONDS:
        # each sample is held to the per-page budget, as in L3: twice the budget = two budgeted samples
        rows = [r for k in pages for r in cap(per[c].get(k, []), limit[k]) + cap(second[c].get(k, []), limit[k])]
        used[c] = size(rows)
        out.append({"name": f"eval-{c}-2x", "rows": with_replay(rows, 0), "quiz": exam, "system": ANSWER_SYS,
                    "seed": 0, "think": 300})
    RUN.save("jobs-2x.json", out)
    RUN.log("ceiling_jobs", budget_1x=sum(limit.values()), used=used)


def score():
    ts, _, _, _ = per_page()
    exams = EXAM.load("exams.json")
    res = {}
    for c in CONDS:
        ans = json.loads((RUN.dir / "remote" / "students" / f"eval-{c}-2x" / "answers.json").read_text())
        ok = []
        for t in ts:
            ok += judge(RUN, [r for r in exams[t["topic"]] if r["vetted"]], ans[t["topic"]])
        res[f"{c}-2x"] = round(sum(ok) / len(ok), 3)
        RUN.log("ceiling_score", cond=f"{c}-2x", acc=res[f"{c}-2x"], n=len(ok))
    RUN.save("ceiling.json", res)


if __name__ == "__main__":
    {"jobs": jobs, "score": score}[sys.argv[1]]()
