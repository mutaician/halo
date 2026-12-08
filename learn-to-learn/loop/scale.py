"""Scaled study, with replay and equal token budgets. Reuses the pages and exam of an earlier smoke run.

  1. study more: ~20 varied notes per page (the learner picks its own strategies, sampled at temperature)
  2. replay: the learner's own answers to general prompts, mixed into every training set (guards old knowledge)
  3. compare at equal tokens: raw pages (repeated), all notes; then best half vs random half of notes per page

Usage (from halo/): .venv/bin/python -m loop.scale --src smoke-riemann --run scale-riemann
"""
import argparse
import gc
import json
import random
import shutil

from loop.common import LEARNER_PATH, Learner, Run
from loop.smoke import APPLY_PROMPT, learn, rank_notes, score

N_STRATEGIES = 10      # distinct strategies per page, each applied twice -> 20 notes per page
REPLAY_FRAC = 0.2      # share of training tokens that is replay

MANY_STRATEGIES = """You will study the document below so that you remember it and can USE it later without seeing it.
List {k} DIFFERENT study strategies for THIS document, each a short concrete instruction. Vary them: explain in your
own words, question-answer flashcards, a timeline, who-did-what table, connect to what you already know, explain it to
a child, work through an example, state each fact in reverse (answer first), compare with related events, list the
numbers and what they mean. One per line, no numbering.

DOCUMENT:
{doc}"""
FALLBACK = ["explain the key facts in your own words", "write question-answer flashcards with exact answers",
            "write a timeline of the events with exact dates", "make a who-did-what list of every person and group",
            "state each fact twice: forwards, then in reverse (the answer first)", "explain it to a curious child",
            "connect it to what you already know about the field", "list every number and date and what it means",
            "write a short news report about it", "write questions a skeptic would ask, with the document's answers"]

REPLAY_PROMPTS = [  # general prompts; the learner's own answers become replay data (keeps its old behaviour)
    "Explain how photosynthesis works.", "Summarise the causes of World War I.", "What is a prime number? Give examples.",
    "Describe the water cycle.", "Explain Newton's three laws of motion.", "What is the capital of Australia and why?",
    "How does a vaccine train the immune system?", "Explain the Pythagorean theorem with an example.",
    "Describe the structure of DNA.", "What was the Renaissance?", "How do plate tectonics cause earthquakes?",
    "Explain supply and demand.", "What is the speed of light and why does it matter?", "Describe the solar system.",
    "Explain what an algorithm is, with an example.", "Who was Ada Lovelace?", "What causes the seasons on Earth?",
    "Explain the difference between weather and climate.", "What is the Fibonacci sequence?",
    "Describe how the heart pumps blood.", "Explain what inflation is.", "What is the theory of evolution?",
    "Describe the main features of the Roman Empire.", "Explain how a computer stores numbers in binary.",
    "What is the derivative of x squared and what does it mean?", "Describe the Great Wall of China.",
    "Explain what an atom is made of.", "What is the Riemann zeta function?", "Explain Euler's identity.",
    "What did Alan Turing contribute to computing?", "Explain what a black hole is.", "Describe the Nile river.",
]


def study_many(run: Run, L: Learner, pages: list[dict]) -> list[dict]:
    if run.load("notes.json"):
        return run.load("notes.json")
    replies = L.chat([MANY_STRATEGIES.format(k=N_STRATEGIES, doc=p["markdown"]) for p in pages], max_new_tokens=400)
    notes = []
    for i, (p, r) in enumerate(zip(pages, replies)):
        strat = [l.strip(" -*0123456789.)\t") for l in r.splitlines()]
        strat = [x for x in dict.fromkeys(strat) if len(x) > 12][:N_STRATEGIES]
        strat += [f for f in FALLBACK if f not in strat][:N_STRATEGIES - len(strat)]
        jobs = strat * 2
        outs = L.chat([APPLY_PROMPT.format(strategy=s, doc=p["markdown"]) for s in jobs], max_new_tokens=700,
                      temperature=0.8)
        notes += [{"page": i, "strategy": s, "text": o} for s, o in zip(jobs, outs)]
        run.log("study", page=i, notes=len(outs), strategies_from_model=len(strat) - len([f for f in FALLBACK if f in strat]))
    run.save("notes.json", notes)
    return notes


def replay(run: Run, L: Learner) -> list[str]:
    if run.load("replay.json"):
        return run.load("replay.json")
    out = L.chat(REPLAY_PROMPTS, max_new_tokens=400)
    run.save("replay.json", out)
    return out


def budget(texts: list[str], tok, n_tokens: int, rng: random.Random) -> list[str]:
    """Cycle through shuffled texts until n_tokens is reached (repeats allowed: equal compute for every condition)."""
    lens = [len(tok(t)["input_ids"]) for t in texts]
    out, total, order = [], 0, []
    while total < n_tokens:
        if not order:
            order = list(range(len(texts))); rng.shuffle(order)
        i = order.pop()
        out.append(texts[i]); total += lens[i]
    return out


def with_replay(texts: list[str], rep: list[str], tok, rng: random.Random) -> list[str]:
    n = sum(len(tok(t)["input_ids"]) for t in texts)
    mix = texts + budget(rep, tok, int(n * REPLAY_FRAC / (1 - REPLAY_FRAC)), rng)
    rng.shuffle(mix)
    return mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    src, run = Run(a.src), Run(a.run)
    for f in ("pages.json", "questions.json", "explore.json"):
        if not (run.dir / f).exists():
            shutil.copy(src.dir / f, run.dir / f)
    for f in src.dir.glob("cache/*.json"):          # reuse cached examiner/web calls
        if not (run.dir / "cache" / f.name).exists():
            shutil.copy(f, run.dir / "cache" / f.name)
    pages, Q = run.load("pages.json"), run.load("questions.json")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LEARNER_PATH)

    L = Learner()
    notes = study_many(run, L, pages)
    rep = replay(run, L)
    results = run.load("results.json") or {}
    if "base" not in results:
        results["base"] = score(run, "base", L, Q); run.save("results.json", results)
    note_tokens = sum(len(tok(n["text"])["input_ids"]) for n in notes)
    run.log("scale", notes=len(notes), note_tokens=note_tokens, replay_docs=len(rep))

    # ranking for step 3 (frozen model, each note against its own page's validation questions)
    if not run.load("note_scores.json"):
        sc = rank_notes(run, L, notes, Q["val"])
        run.save("note_scores.json", sc)
    sc = run.load("note_scores.json")
    del L; gc.collect()

    rng = random.Random(0)
    best, rnd = [], []
    for pg in sorted({n["page"] for n in notes}):
        idx = [i for i, n in enumerate(notes) if n["page"] == pg]
        order = sorted(idx, key=lambda i: (-sc[i], rng.random()))      # ties broken at random
        best += order[:len(idx) // 2]
        rnd += random.Random(100 + pg).sample(idx, len(idx) // 2)
    run.log("rank", overlap_best_random=len(set(best) & set(rnd)), half=len(best),
            mean_score_best=round(sum(sc[i] for i in best) / len(best), 3),
            mean_score_random=round(sum(sc[i] for i in rnd) / len(rnd), 3))

    half_tokens = note_tokens // 2
    conditions = {
        "raw_x": budget([p["markdown"] for p in pages], tok, note_tokens, random.Random(1)),   # step 1+2
        "notes_all": [n["text"] for n in notes],
        "notes_best_half": budget([notes[i]["text"] for i in best], tok, half_tokens, random.Random(2)),  # step 3
        "notes_random_half": budget([notes[i]["text"] for i in rnd], tok, half_tokens, random.Random(3)),
    }
    for name, texts in conditions.items():
        if name in results:
            continue
        train = with_replay(texts, rep, tok, random.Random(4))
        learn(run, name, train, epochs=a.epochs)
        results[name] = score(run, name, Learner(str(run.path(f"adapters/{name}"))), Q)
        run.save("results.json", results)
        gc.collect()
        shutil.rmtree(run.path(f"adapters/{name}"), ignore_errors=True)   # keep disk use small
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
