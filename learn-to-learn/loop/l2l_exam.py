"""L3's independent exams: the Examiner writes them for the held-out topics, then they are vetted as in loop/vet.py.

Never used in training or in choosing what to train on (rewards come from the learner's own self-quiz); only the
final measurement reads them. Vetted = not known closed-book by a 2024-cutoff model, and confirmed by a source on
another site than the page the question came from.

  .venv/bin/python -m loop.l2l_exam
"""
from concurrent.futures import ThreadPoolExecutor

from loop.common import Run, examiner, parse_json
from loop.l2l import split
from loop.smoke import judge
from loop.vet import domain, novelty, verify

RUN = Run("l2l-exam")
N_TEST = 8          # held-out topics measured in L3
PER_PAGE = 12

EXAM = """Write {n} exam questions testing whether a student LEARNED the page below (closed book). Topic: {topic}.
SHORT checkable answers (name, number, date, short phrase). Mix: half recall (asked in different words than the page),
a quarter reverse (the fact asked backwards), a quarter use (apply a fact to a small new case). Only the SUBSTANCE
(who did what, results, claims, dates, reactions); never the web page itself, never pure arithmetic, never answerable
by someone who knows everything up to 2024 without reading the page. All different facts.
JSON list of {{"q":..., "a":..., "type":...}}.

PAGE:
{page}"""


def main():
    _, held = split()
    out, summary = {}, {}
    for t in held[:N_TEST]:
        qs = []
        for i, p in enumerate(t["pages"]):
            try:
                got = parse_json(examiner(RUN, EXAM.format(n=PER_PAGE, topic=t["topic"], page=p["markdown"]),
                                          kind="l2lexam"))
            except ValueError:
                got = []
            qs += [dict(q, page=i) for q in got if isinstance(q, dict) and q.get("q") and q.get("a")][:PER_PAGE]
        closed = novelty(RUN, qs)
        known = judge(RUN, qs, closed)
        with ThreadPoolExecutor(4) as ex:
            checks = list(ex.map(lambda q: verify(RUN, q, domain(t["pages"][q["page"]]["url"])), qs))
        rows = [{"q": q["q"], "a": q["a"], "type": q.get("type"), "page": q["page"], "closed_book": c,
                 "known_before": k, **v, "vetted": (not k) and v["verdict"] == "confirmed"}
                for q, c, k, v in zip(qs, closed, known, checks)]
        out[t["topic"]] = rows
        summary[t["topic"]] = {"questions": len(rows), "known_before": sum(r["known_before"] for r in rows),
                               "confirmed": sum(r["verdict"] == "confirmed" for r in rows),
                               "vetted": sum(r["vetted"] for r in rows)}
        RUN.log("exam", topic=t["topic"], **summary[t["topic"]])
        RUN.save("exams.json", out)
    RUN.save("summary.json", summary)


if __name__ == "__main__":
    main()
