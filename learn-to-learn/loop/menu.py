"""Learn-to-learn at the level of STUDY STRATEGIES (not single notes).

1. A fixed menu of 8 strategy types. For every page of every topic the learner writes 2 notes per strategy,
   then turns each note into its own practice questions (the format that works, see loop.qa).
2. Strategy score = how much training on that strategy's practice questions (whole topic) raises the topic's
   validation accuracy (30 questions), measured on each topic separately.
3. Transfer test (leave one topic out): rank strategies using the OTHER two topics only, then on the held-out topic
   train on the top-3 strategies vs all 8 (uniform), same tokens, and score on its 80-100 test questions.
   If the learned mix wins on held-out topics, the model has learned something about HOW to study.

Usage (from halo/): .venv/bin/python -m loop.menu
"""
import gc
import json
import random
import shutil

from loop.common import LEARNER_PATH, Learner, Run
from loop.qa import chat_text, make_qa
from loop.scale import budget, with_replay
from loop.smoke import APPLY_PROMPT, answer, judge, learn, score

TOPICS = {"riemann": "qa-riemann", "worldcup": "qa-worldcup", "nobelmed": "qa-nobelmed"}
MENU = {
    "paraphrase": "explain every key fact in your own words, keeping names, numbers and dates exact",
    "flashcards": "write question-answer flashcards, one fact per card, with exact short answers",
    "timeline": "write a timeline: every event in date order with exact dates and who was involved",
    "who_did_what": "make a list of every person, group and thing in the document and exactly what each did or is",
    "reverse": "state each fact twice: once normally, once backwards (start from the answer and name the subject)",
    "connect": "connect each new fact to things you already know about the field, saying what is new",
    "apply": "invent small new situations and work out how the document's facts apply to them",
    "teach_child": "explain the document to a curious child, keeping every name, number and date exact",
}
NOTES_PER = 2
PROBE_TOKENS = 12000      # equal training tokens per strategy probe
FINAL_TOKENS = 40000      # equal training tokens per final condition


def build(topic: str, src: str) -> tuple[Run, list, list, dict]:
    run, s = Run(f"menu-{topic}"), Run(src)
    for f in ("pages.json", "questions.json", "replay.json"):
        if not (run.dir / f).exists():
            shutil.copy(s.dir / f, run.dir / f)
    for f in s.dir.glob("cache/*.json"):
        if not (run.dir / "cache" / f.name).exists():
            shutil.copy(f, run.dir / "cache" / f.name)
    pages = run.load("pages.json")
    notes = run.load("notes.json")
    if not notes:
        L = Learner()
        jobs = [(i, k) for i in range(len(pages)) for k in MENU for _ in range(NOTES_PER)]
        outs = L.chat([APPLY_PROMPT.format(strategy=MENU[k], doc=pages[i]["markdown"]) for i, k in jobs],
                      max_new_tokens=700, temperature=0.8)
        notes = [{"page": i, "strategy": k, "text": o} for (i, k), o in zip(jobs, outs)]
        run.save("notes.json", notes)
        qa = make_qa(run, L, notes)
        run.log("menu_build", notes=len(notes), qa=len(qa))
        del L; gc.collect()
    return run, notes, run.load("qa.json"), run.load("questions.json")


def val_acc(run: Run, L: Learner, Q: dict) -> float:
    ok = judge(run, Q["val"], answer(L, Q["val"]))
    return sum(ok) / len(ok)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LEARNER_PATH)
    data = {t: build(t, src) for t, src in TOPICS.items()}

    # ---- 2. strategy scores per topic
    for t, (run, notes, qa, Q) in data.items():
        sc = run.load("strategy_scores.json") or {}
        if "_base" not in sc:
            sc["_base"] = val_acc(run, Learner(), Q); run.save("strategy_scores.json", sc)
        for k in MENU:
            if k in sc:
                continue
            ids = {i for i, n in enumerate(notes) if n["strategy"] == k}
            texts = [chat_text(tok, x["q"], x["a"]) for x in qa if x["note"] in ids]
            if not texts:
                sc[k] = None; continue
            name = f"probe_{k}"
            learn(run, name, budget(texts, tok, PROBE_TOKENS, random.Random(0)), epochs=3, packing=True)
            sc[k] = round(val_acc(run, Learner(str(run.path(f"adapters/{name}"))), Q) - sc["_base"], 3)
            run.save("strategy_scores.json", sc)
            shutil.rmtree(run.path(f"adapters/{name}"), ignore_errors=True)
            gc.collect()
            run.log("strategy", strategy=k, qa_pairs=len(texts), val_gain=sc[k])

    table = {t: data[t][0].load("strategy_scores.json") for t in data}
    print(json.dumps(table, indent=1))

    # ---- 3. leave-one-topic-out transfer
    out = {}
    for held, (run, notes, qa, Q) in data.items():
        others = [t for t in data if t != held]
        mean = {k: sum(table[o][k] or 0 for o in others) / len(others) for k in MENU}
        top = sorted(MENU, key=lambda k: -mean[k])[:3]
        results = run.load("results.json") or {}
        for name, keep in (("learned_top3", set(top)), ("uniform_all8", set(MENU))):
            if name in results:
                continue
            ids = {i for i, n in enumerate(notes) if n["strategy"] in keep}
            texts = [chat_text(tok, x["q"], x["a"]) for x in qa if x["note"] in ids]
            learn(run, name, with_replay(budget(texts, tok, FINAL_TOKENS, random.Random(1)), run.load("replay.json"),
                                          tok, random.Random(2)), epochs=3, packing=True)
            results[name] = score(run, name, Learner(str(run.path(f"adapters/{name}"))), Q)
            results[name]["strategies"] = sorted(keep)
            run.save("results.json", results)
            shutil.rmtree(run.path(f"adapters/{name}"), ignore_errors=True)
            gc.collect()
        out[held] = {"top3_from_other_topics": top, **{k: v["test"] for k, v in results.items()}}
        run.log("transfer", held_out=held, top3=top, learned=results["learned_top3"]["test"],
                uniform=results["uniform_all8"]["test"])
    print(json.dumps(out, indent=1))
    Run("menu-summary").save("summary.json", {"strategy_val_gain": table, "transfer": out})


if __name__ == "__main__":
    main()
