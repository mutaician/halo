"""L3: does the learned study policy teach better on topics it never saw? (L2L.md)

Held-out topics, the same character budget per page for every condition, a fresh student per condition (Halo on
Modal), scored by the Examiner on the vetted held-out exams (loop/l2l_exam.py), exam settings as in M0.
Conditions:
  raw      the page text itself, cut to the budget (no study at all)
  recipe   the base model following our best hand-designed recipe (H4: drill each fact from several angles)
  r0       the base model, its own free-form approach (round 0 of the policy)
  r<k>     the study policy after k rounds of learning to learn (base + study LoRA, generated on the H200)

  .venv/bin/python -m loop.l2l_eval prompts                 # held-out study prompts for the H200 policy samplers
  modal run --detach modal_m0.py::gen_main --policy r1 --prompts runs/l2l-eval/prompts.json --name eval-r1
  .venv/bin/python -m loop.l2l_eval material                # raw / recipe / r0 (Tinker) + r<k> (downloaded)
  modal run --detach modal_m0.py::students_main --jobs runs/l2l-eval/jobs.json
  .venv/bin/python -m loop.l2l_eval score
"""
import json
import sys

from loop.common import Run
from loop.l2l import BUDGET_CHARS, parse_examples, split, study_prompt, with_replay
from loop.l2l_exam import N_TEST, RUN as EXAM
from loop.l2l_topics import ANSWER_SYS
from loop.smoke import judge
from loop.tinker_gen import Tinker

RUN = Run("l2l-eval")
POLICIES = ["r1", "r2"]
LATE = ["grpo", "grpo2"]          # added after the first L3 run: held to the per-page budget the first five conditions set

RECIPE = """You will be tested later on what this page says, closed book. Write practice examples that drill every
key fact from several angles: who, what, when, where, and backwards (give the answer, ask for the subject). Each
example has a PROMPT (a question) and a RESPONSE (its exact short answer). Use at most about {words} words in total.
Write each example exactly as:
PROMPT: <text>
RESPONSE: <text>

PAGE:
{page}"""


def topics():
    exams = EXAM.load("exams.json")
    _, held = split()
    return [t for t in held[:N_TEST] if sum(r["vetted"] for r in exams.get(t["topic"], [])) >= 10]


def prompts():
    """For all N_TEST held-out topics (so the H200 can sample before the exams are vetted); filtered later."""
    _, held = split()
    ts = held[:N_TEST]
    RUN.save("prompts.json", [study_prompt(p["markdown"]) for t in ts for p in t["pages"]])
    RUN.save("prompt_keys.json", [[t["topic"], i] for t in ts for i in range(len(t["pages"]))])
    RUN.log("prompts", topics=len(ts), prompts=sum(len(t["pages"]) for t in ts))


def raw_rows(page: str) -> list[dict]:
    rows, i = [], 0
    while i < min(len(page), BUDGET_CHARS):
        chunk = page[i:min(i + 600, BUDGET_CHARS)]
        rows.append({"messages": [{"role": "user", "content": "Continue the article."},
                                  {"role": "assistant", "content": chunk}]})
        i += 600
    return rows


def size(rows: list) -> int:
    return sum(len(m["content"]) for r in rows for m in r["messages"])


def cap(rows: list, limit: int, cut: bool = False) -> list:
    """Rows in order up to `limit` characters; with `cut` (raw page text) the last row is trimmed to fit exactly."""
    out, used = [], 0
    for r in rows:
        if used + size([r]) > limit:
            room = limit - used - len(r["messages"][0]["content"])
            if cut and room > 50:
                out.append({"messages": [r["messages"][0], dict(r["messages"][1], content=r["messages"][1]["content"][:room])]})
            break
        out.append(r)
        used += size([r])
    return out


def material():
    """Study material per condition and page, then the equal-budget rule: on every page, each condition keeps only
    as many characters as the condition that wrote least for that page, so conditions differ only in what they
    wrote, never in how much."""
    ts, per, pages, limit = per_page()
    conds = {c: [r for k in pages for r in cap(per[c].get(k, []), limit[k], cut=(c == "raw"))] for c in per}
    exams = EXAM.load("exams.json")
    exam = {t["topic"]: [{"q": r["q"], "a": r["a"]} for r in exams[t["topic"]] if r["vetted"]] for t in ts}
    jobs = [{"name": f"eval-{c}", "rows": with_replay(rows, 0), "quiz": exam, "system": ANSWER_SYS, "seed": 0,
             "think": 300} for c, rows in conds.items()]
    RUN.save("jobs.json", jobs)
    RUN.save("material.json", conds)
    RUN.log("material", budget_chars=sum(limit.values()),
            uncapped={c: sum(size(v) for v in per[c].values()) for c in per},
            used={c: size(r) for c, r in conds.items()})


def per_page():
    """condition -> (topic, page) -> rows, and the per-page budget the first five conditions set."""
    ts = topics()
    T = Tinker(RUN)
    keys = [tuple(k) for k in RUN.load("prompt_keys.json")]
    keep = {t["topic"] for t in ts}
    per = {"raw": {}, "recipe": {}, "r0": {}}   # condition -> (topic, page) -> rows
    for t in ts:
        pages = [p["markdown"] for p in t["pages"]]
        rec = T.think([RECIPE.format(words=BUDGET_CHARS // 6, page=p) for p in pages], max_new=1100, think=400,
                      temperature=1.0, salt="|eval-recipe")
        own = T.think([study_prompt(p) for p in pages], max_new=1100, think=400, temperature=1.0, salt="|eval-r0")
        for i, p in enumerate(pages):
            per["raw"][(t["topic"], i)] = raw_rows(p)
            per["recipe"][(t["topic"], i)] = parse_examples(rec[i])[1]
            per["r0"][(t["topic"], i)] = parse_examples(own[i])[1]
    for pol in POLICIES:
        gen = json.loads((RUN.dir / "remote" / f"eval-{pol}.json").read_text())[0]
        assert len(gen) == len(keys)
        per[pol] = {k: parse_examples(x)[1] for k, x in zip(keys, gen) if k[0] in keep}
    for pol in LATE:
        f = RUN.dir / "remote" / f"eval-{pol}.json"
        if f.exists():
            gen = json.loads(f.read_text())[0]
            per[pol] = {k: parse_examples(x)[1] for k, x in zip(keys, gen) if k[0] in keep}
    pages = list(per["r0"])
    limit = {k: min(size(per[c].get(k, [])) for c in per if c not in LATE) for k in pages}
    return ts, per, pages, limit


def score():
    exams = EXAM.load("exams.json")
    ts = topics()
    res = {}
    T = Tinker(RUN)   # no training at all: the base model on Tinker (same scores as on the H200, loop/tinker_gen.py)
    base_ok = []
    for t in ts:
        qs = [r for r in exams[t["topic"]] if r["vetted"]]
        base_ok += judge(RUN, qs, T.think([q["q"] for q in qs], max_new=48, think=300, temperature=0.0,
                                          system=ANSWER_SYS))
    res["base"] = {"mean_over_questions": round(sum(base_ok) / len(base_ok), 3), "n": len(base_ok)}
    RUN.log("score", cond="base", acc=res["base"]["mean_over_questions"], n=len(base_ok))
    for c in ["raw", "recipe", "r0"] + POLICIES + [x for x in LATE if (RUN.dir / "remote" / "students" / f"eval-{x}").exists()]:
        ans = json.loads((RUN.dir / "remote" / "students" / f"eval-{c}" / "answers.json").read_text())
        per, allok = {}, []
        for t in ts:
            qs = [r for r in exams[t["topic"]] if r["vetted"]]
            ok = judge(RUN, qs, ans[t["topic"]])
            per[t["topic"]] = round(sum(ok) / len(ok), 3)
            allok += ok
        res[c] = {"mean_over_questions": round(sum(allok) / len(allok), 3), "n": len(allok), "per_topic": per}
        RUN.log("score", cond=c, acc=res[c]["mean_over_questions"], n=len(allok))
    RUN.save("results.json", res)


if __name__ == "__main__":
    {"prompts": prompts, "material": material, "score": score}[sys.argv[1]]()
