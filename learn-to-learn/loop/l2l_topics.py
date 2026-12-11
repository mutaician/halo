"""L0 of the learning-to-learn plan (L2L.md): the topic pool, found and quizzed by the learner itself.

1. discover: recent news is searched (Firecrawl); the learner reads the headlines and picks distinct events to study,
   writing its own search query for each; their pages are fetched.
2. quiz: the frozen base learner writes questions from each topic's pages, answers them closed-book, and grades its
   own answers. What it already knows is dropped; what is left is the topic's self-quiz, the reward for L1-L2.
   A topic is a gap when enough of its quiz is new to the model.
The Examiner is not used here. Sampling is the base model on Tinker (free).

  .venv/bin/python -m loop.l2l_topics discover | quiz
"""
import json
import random
import re
import sys

from loop.common import Run, parse_json, web_search
from loop.h4 import GRADE, norm, parse_qa
from loop.smoke import clean
from loop.tinker_gen import Tinker

RUN = Run("l2l")
PAGE_CHARS = 6000
N_PAGES = 5
OLD = ("riemann", "world cup", "nobel")   # the three M0 topics are held out separately
CATEGORIES = ["science discovery", "space mission", "medicine study", "technology launch", "AI model release",
              "sports final", "football transfer", "tennis tournament", "election result", "court ruling",
              "business acquisition", "economy report", "climate disaster", "film festival award",
              "music award", "archaeology find", "chess championship", "cycling race"]

PICK = """Here are recent news headlines (late 2026), which are after your training data. Pick {n} distinct, specific
events to study (one event each, not a general theme; skip anything about the Riemann hypothesis, the 2026 World Cup or
the Nobel prize). For each, write a web search query that would find detailed articles about it.
Reply as JSON: [{{"topic": "<short name>", "query": "<search query>"}}]

HEADLINES:
{heads}"""

QUIZ = """Here is a web page. Write 12 quiz questions about the specific facts in it (names, numbers, dates, results,
who did what), each with its exact short answer (a name, number, date or short phrase). Different facts for each
question; never about the web page itself. One per line, in this exact form:
Q: <question> || A: <answer>

PAGE:
{page}"""

ANSWER_SYS = "Answer with only the short answer (a name, number, date or short phrase). No explanation."


def discover(n_topics: int = 24):
    heads = []
    for c in CATEGORIES:
        for p in web_search(RUN, f"{c} news November 2026", limit=8):
            if p.get("title"):
                heads.append(p["title"].strip())
    heads = list(dict.fromkeys(h for h in heads if not any(o in h.lower() for o in OLD)))
    RUN.log("headlines", n=len(heads))
    T = Tinker(RUN)
    reply = T.think([PICK.format(n=n_topics + 8, heads="\n".join(f"- {h}" for h in heads))],
                    max_new=2500, think=800, temperature=0.0)[0]
    picks = [p for p in parse_json(reply) if isinstance(p, dict) and p.get("query")]
    topics = []
    for p in picks:
        pages, seen = [], set()
        for r in web_search(RUN, p["query"], limit=8):
            md = clean(r["markdown"] or "")
            if r["url"] and r["url"] not in seen and len(md) > 1500 and "youtube" not in r["url"]:
                seen.add(r["url"])
                pages.append({"url": r["url"], "title": r["title"], "markdown": md[:PAGE_CHARS]})
        if len(pages) >= 3:
            topics.append({"topic": p["topic"], "query": p["query"], "pages": pages[:N_PAGES]})
        RUN.log("topic", topic=p["topic"], pages=len(pages))
    RUN.save("topics.json", topics)


def selfgrade(T: Tinker, qs: list[dict], preds: list[str]) -> list[bool]:
    """The learner marks its own answers against reference answers (exact match first, then its own judgement)."""
    ok = [bool(p) and (norm(q["a"]) == norm(p) or norm(q["a"]) in norm(p)) for q, p in zip(qs, preds)]
    ask = [i for i, o in enumerate(ok) if not o and preds[i]]
    verdicts = T.think([GRADE.format(q=qs[i]["q"], a=qs[i]["a"], p=preds[i]) for i in ask], max_new=8, think=150,
                       temperature=0.0)
    for i, v in zip(ask, verdicts):
        ok[i] = v.strip().upper().startswith("YES")
    return ok


STOP = {"2026", "november", "update", "results", "result", "new", "the", "of", "and", "after", "global", "us", "u.s."}


def dedupe(topics: list[dict]) -> list[dict]:
    """Topics must not share facts: one student fine-tune scores several topics at once (L2L.md), so two topics
    on the same story would leak into each other. Drop a topic that shares a page URL, or two name words, with a
    topic that has more pages."""
    words = lambda t: {w for w in re.findall(r"[\w.]+", t["topic"].lower()) if w not in STOP and len(w) > 2}
    kept = []
    for t in sorted(topics, key=lambda t: -len(t["pages"])):
        urls = {p["url"] for p in t["pages"]}
        clash = [k for k in kept if urls & {p["url"] for p in k["pages"]} or len(words(t) & words(k)) >= 2
                 or ({"ai", "llm", "model", "models"} & words(t) and {"ai", "llm", "model", "models"} & words(k))
                 or ({"artemis", "spacecraft"} & words(t) and {"artemis", "spacecraft"} & words(k))
                 or ({"satellites"} & words(t) and {"satellites"} & words(k))
                 or ({"niño", "nino"} & words(t) and {"niño", "nino"} & words(k))
                 or ({"election", "elections", "midterm"} & words(t) and {"election", "elections", "midterm"} & words(k))]
        if clash:
            RUN.log("dedupe_drop", topic=t["topic"], clashes_with=clash[0]["topic"])
        else:
            kept.append(t)
    return kept


def quiz(min_novel: int = 30):
    topics = dedupe(RUN.load("topics.json"))
    T = Tinker(RUN)
    out = []
    for t in topics:
        outs = T.think([QUIZ.format(page=p["markdown"]) for p in t["pages"]], max_new=900, think=400, temperature=0.0)
        qs, seen = [], set()
        for i, o in enumerate(outs):
            for q, a in parse_qa(o):
                if norm(q) not in seen:
                    seen.add(norm(q))
                    qs.append({"q": q, "a": a, "page": i})
        closed = T.think([q["q"] for q in qs], max_new=48, think=300, temperature=0.0, system=ANSWER_SYS)
        known = selfgrade(T, qs, closed)
        novel = [q for q, k in zip(qs, known) if not k]
        rec = dict(t, quiz=novel, n_quiz_written=len(qs), base_known=round(sum(known) / max(1, len(qs)), 3))
        out.append(rec)
        RUN.log("quiz", topic=t["topic"], written=len(qs), base_known=rec["base_known"], novel=len(novel))
    keep = [t for t in out if len(t["quiz"]) >= min_novel and t["base_known"] <= 0.35]
    rng = random.Random(0)
    rng.shuffle(keep)
    RUN.save("pool.json", keep)
    RUN.log("pool", kept=len(keep), of=len(out))


if __name__ == "__main__":
    {"discover": discover, "quiz": quiz}[sys.argv[1]]()
