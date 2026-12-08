"""H4: self-test and re-study. The learner finds what did not stick, and studies only that again.

Round 1 is a trained M0 adapter (variant d). Then:
  1. paraphrase  (Tinker, base learner)  each practice fact asked in new words, never trained on
  2. selftest    (H200, trained learner) answers the paraphrases closed-book    modal run modal_m0.py::selftest_main
  3. grade       (Tinker, base learner)  the learner marks its own answers against its own practice answers
  4. restudy     (Tinker, base learner)  for each missed fact, 5 new practice questions from the note it came from;
                                         the control gets the same number of rows for randomly chosen facts
  5. train       (H200, Halo)            variants h4 / h4ctl = d's data + those rows   modal run modal_m0.py --variant h4
The Examiner is not used until the final exam; every step above is the learner's own.

  .venv/bin/python -m loop.h4 paraphrase | grade | restudy
"""
import json
import random
import re
import sys

from loop.common import Run
from loop.tinker_gen import Tinker

ROUND1 = "d"
REMOTE = Run("m0").dir / "remote/m0"

PARA = """Rewrite this question so that it asks for exactly the same fact in different words (change the wording and
sentence structure; do not add or remove information). Output only the new question.

Question: {q}
Answer: {a}"""

GRADE = """A student answered a question. Does the student's answer give the same fact as the reference answer?
Ignore wording, capitalisation and extra detail; a vaguer or different fact is wrong. Reply with only YES or NO.

Question: {q}
Reference answer: {a}
Student answer: {p}"""

RESTUDY = """Here are your study notes. When tested, you could not recall this fact:
Q: {q} || A: {a}

Write 5 new practice questions that drill this one fact from different angles: who, what, when, where, and
backwards (give the answer, ask for the subject). Use the notes for context. Each with its exact short answer
(a name, number, date or short phrase). One per line, in this exact form:
Q: <question> || A: <answer>

NOTES:
{note}"""


def parse_qa(text: str) -> list[tuple[str, str]]:   # same as modal_m0.parse_qa
    pairs = []
    for line in text.splitlines():
        if "||" in line and "Q:" in line and "A:" in line:
            q, a = line.split("||", 1)
            q, a = q.split("Q:", 1)[-1].strip(), a.split("A:", 1)[-1].strip()
            if 8 < len(q) < 300 and 0 < len(a) < 120:
                pairs.append((q, a))
    return pairs


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def paraphrase():
    run = Run("h4")
    P = json.loads((REMOTE / "practice.json").read_text())
    T = Tinker(run)
    probes = {}
    for t, ps in P.items():
        out = T.think([PARA.format(q=x["q"], a=x["a"]) for x in ps], max_new=100, think=200, temperature=0.0)
        probes[t] = [dict(x, i=i, pq=o.splitlines()[0].strip() if o else "") for i, (x, o) in enumerate(zip(ps, out))]
        probes[t] = [x for x in probes[t] if len(x["pq"]) > 8 and norm(x["pq"]) != norm(x["q"])]
        run.log("paraphrase", topic=t, facts=len(ps), probes=len(probes[t]))
    run.save("probes.json", probes)


def grade():
    run = Run("h4")
    probes = run.load("probes.json")
    preds = json.loads((REMOTE / f"selftest-{ROUND1}.json").read_text())
    T = Tinker(run)
    graded = {}
    for t, xs in probes.items():
        ps = preds[t]
        exact = [bool(p) and (norm(x["a"]) == norm(p) or norm(x["a"]) in norm(p)) for x, p in zip(xs, ps)]
        ask = [i for i, e in enumerate(exact) if not e and ps[i]]
        verdicts = T.think([GRADE.format(q=xs[i]["pq"], a=xs[i]["a"], p=ps[i]) for i in ask], max_new=8, think=150,
                           temperature=0.0)
        ok = list(exact)
        for i, v in zip(ask, verdicts):
            ok[i] = v.strip().upper().startswith("YES")
        graded[t] = [dict(x, pred=p, ok=o) for x, p, o in zip(xs, ps, ok)]
        run.log("grade", topic=t, probes=len(xs), recalled=round(sum(ok) / len(ok), 3), exact=sum(exact),
                judged=len(ask))
    run.save("selftest.json", graded)


def restudy():
    run = Run("h4")
    graded = run.load("selftest.json")
    N = json.loads((REMOTE / "notes.json").read_text())
    T = Tinker(run)
    rng = random.Random(0)
    extra = {"h4": [], "h4ctl": []}
    stats = {}
    for t, xs in graded.items():
        note = {(n["page"], n["strategy"]): n["text"] for n in N[t]}
        missed = [x for x in xs if not x["ok"]]
        control = rng.sample(xs, len(missed))   # same number of facts, chosen without looking at the self-test
        for name, facts in (("h4", missed), ("h4ctl", control)):
            outs = T.think([RESTUDY.format(q=x["q"], a=x["a"], note=note[(x["page"], x["strategy"])]) for x in facts],
                           max_new=600, think=400)
            rows = [{"q": q, "a": a} for o in outs for q, a in parse_qa(o)]
            extra[name] += [{"messages": [{"role": "user", "content": r["q"]}, {"role": "assistant", "content": r["a"]}]}
                            for r in rows]
            stats[f"{t}_{name}"] = {"facts": len(facts), "rows": len(rows)}
            run.log("restudy", topic=t, arm=name, facts=len(facts), rows=len(rows))
    run.save("restudy_stats.json", stats)
    m0 = Run("m0")
    inputs = m0.load("inputs.json")
    inputs["extra_rows"] = extra
    m0.save("inputs.json", inputs)
    run.save("extra_rows.json", extra)


if __name__ == "__main__":
    {"paraphrase": paraphrase, "grade": grade, "restudy": restudy}[sys.argv[1]]()
