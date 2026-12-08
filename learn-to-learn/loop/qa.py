"""Fix 1 (retrieval): the learner turns its own notes into question-answer practice and trains on it as chat.
Fix 3 (noise): a bigger exam, 20 new test questions per page (100), different facts from the validation set.

Usage (from halo/): .venv/bin/python -m loop.qa --src scale-riemann --run qa-riemann
"""
import argparse
import gc
import json
import random
import shutil

from loop.common import LEARNER_PATH, Learner, Run, examiner, parse_json
from loop.scale import budget, replay, study_many, with_replay
from loop.smoke import learn, score

QA_PROMPT = """Here are your study notes. Write 10 practice questions that test the facts in them, each with its exact
short answer (a name, number, date or short phrase). Ask each fact in different ways: who did it, what they did, when,
and backwards (give the answer, ask for the subject). One per line, in this exact form:
Q: <question> || A: <answer>

NOTES:
{note}"""


def big_exam(run: Run, topic: str, per_page: int = 20):
    Q = run.load("questions.json")
    if Q.get("big"):
        return Q
    pages, test = run.load("pages.json"), []
    for i, p in enumerate(pages):
        avoid = "\n".join(q["q"] for q in Q["val"] if q["page"] == i)
        qs = parse_json(examiner(run, f"""Write {per_page} exam questions testing whether a student LEARNED the page below
(closed book). Topic: {topic}. SHORT checkable answers (name, number, date, short phrase). Mix: half recall (asked
in different words than the page), a quarter reverse (the fact asked backwards), a quarter use (apply to a small new case).
Only the SUBSTANCE (who did what, results, claims, methods, dates, reactions); never the web page itself, never pure
arithmetic, never answerable by someone who knows everything up to 2024 without reading the page. All different facts,
and DIFFERENT facts from these questions, which are already used:
{avoid}
JSON list of {{"q":..., "a":..., "type":...}}.

PAGE:
{p['markdown']}""", kind="bigexam"))
        test += [dict(q, page=i) for q in qs if isinstance(q, dict) and q.get("q") and q.get("a")][:per_page]
    Q = {"val": Q["val"], "test": test, "old": Q["old"], "big": True}
    run.save("questions.json", Q)
    run.log("big_exam", test=len(test))
    return Q


def make_qa(run: Run, L: Learner, notes: list[dict]) -> list[dict]:
    if run.load("qa.json"):
        return run.load("qa.json")
    replies = L.chat([QA_PROMPT.format(note=n["text"]) for n in notes], max_new_tokens=600, temperature=0.7)
    qa = []
    for ni, (n, r) in enumerate(zip(notes, replies)):
        for line in r.splitlines():
            if "||" in line and "Q:" in line and "A:" in line:
                q, a = line.split("||", 1)
                q, a = q.split("Q:", 1)[1].strip(), a.split("A:", 1)[1].strip()
                if 8 < len(q) < 300 and 0 < len(a) < 120:
                    qa.append({"page": n["page"], "note": ni, "q": q, "a": a})
    run.save("qa.json", qa)
    return qa


def chat_text(tok, q: str, a: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                                   tokenize=False, enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--topic", default="Riemann hypothesis: recent research papers and progress (2024-2026)")
    a = ap.parse_args()
    src, run = Run(a.src), Run(a.run)
    for f in ("pages.json", "questions.json", "notes.json", "replay.json"):
        if not (run.dir / f).exists() and (src.dir / f).exists():
            shutil.copy(src.dir / f, run.dir / f)
    for f in src.dir.glob("cache/*.json"):
        if not (run.dir / "cache" / f.name).exists():
            shutil.copy(f, run.dir / "cache" / f.name)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LEARNER_PATH)
    Q = big_exam(run, a.topic)
    L = Learner()
    pages = run.load("pages.json")
    notes = study_many(run, L, pages)      # 20 notes per page (skipped if copied from src)
    rep = replay(run, L)
    qa = make_qa(run, L, notes)
    tq = {q["q"].lower().strip() for q in Q["test"]}
    run.log("qa", pairs=len(qa), per_note=round(len(qa) / len(notes), 1),
            identical_to_test=sum(x["q"].lower().strip() in tq for x in qa))
    results = run.load("results.json") or {}
    if "base" not in results:
        results["base"] = score(run, "base", L, Q); run.save("results.json", results)
    del L; gc.collect()

    note_tokens = sum(len(tok(n["text"])["input_ids"]) for n in notes)
    qa_texts = [chat_text(tok, x["q"], x["a"]) for x in qa]
    note_texts = [n["text"] for n in notes]
    conditions = {   # equal token budgets
        "raw_x": budget([p["markdown"] for p in pages], tok, note_tokens, random.Random(1)),
        "notes_all": note_texts,
        "qa_only": budget(qa_texts, tok, note_tokens, random.Random(2)),
        "notes_plus_qa": budget(note_texts, tok, note_tokens // 2, random.Random(3))
                         + budget(qa_texts, tok, note_tokens // 2, random.Random(4)),
    }
    for name, texts in conditions.items():
        if name in results:
            continue
        learn(run, name, with_replay(texts, rep, tok, random.Random(5)), epochs=3)
        results[name] = score(run, name, Learner(str(run.path(f"adapters/{name}"))), Q)
        run.save("results.json", results)
        gc.collect()
        shutil.rmtree(run.path(f"adapters/{name}"), ignore_errors=True)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
