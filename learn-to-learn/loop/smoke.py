"""Smoke test of the learn-from-the-web loop on one topic, small scale, local GPU.

  explore -> questions -> study -> learn -> test -> learn-to-learn (one round)

Usage (from halo/):  .venv/bin/python -m loop.smoke --topic "..." --run smoke-<name> [--steps explore,questions,...]
Each step saves its output under runs/<run>/ and is skipped when that output exists (delete it to redo a step).
"""
import argparse
import gc
import json
import random
import re

from loop.common import Learner, Run, match, parse_json, examiner, web_search

PAGE_CHARS = 6000          # per page fed to study / examiner
N_PAGES = 5


# ---------------------------------------------------------------- 1. explore
def clean(md: str) -> str:
    """Strip page furniture: images, link URLs, nav/ad/subscribe lines, very short lines."""
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)                 # images
    md = re.sub(r"\[([^\]]*)\]\((?:https?:)?//[^)]*\)", r"\1", md)  # links -> text
    md = re.sub(r"https?://\S+", "", md)
    junk = re.compile(r"subscribe|sign up|newsletter|cookie|advertis|gift of|% off|log in|share this|read more|"
                      r"follow us|all rights reserved|privacy policy", re.I)
    lines = [l for l in md.splitlines() if not junk.search(l) and (len(l.strip()) > 40 or l.strip().startswith("#"))]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def explore(run: Run, topic: str, L: Learner):
    """The learner quizzes itself, then reads the web. Gaps = its answers the pages contradict or can't support."""
    probe = L.chat([f"Topic: {topic}\n\nWrite 8 short factual questions someone should be able to answer about "
                    f"this topic as of late 2026, each with your own best short answer and a confidence 0-1. "
                    f"Reply as JSON: [{{\"q\": ..., \"a\": ..., \"conf\": ...}}]"], max_new_tokens=700)[0]
    try:
        selfq = parse_json(probe)
    except ValueError:
        selfq = []
    queries = [f"{topic} 2026", f"{topic} latest developments"]
    pages, seen = [], set()
    for q in queries:
        for p in web_search(run, q, limit=4):
            md = clean(p["markdown"])
            if p["url"] and p["url"] not in seen and len(md) > 800:
                seen.add(p["url"]); pages.append({**p, "markdown": md[:PAGE_CHARS], "query": q})
    pages = pages[:N_PAGES]
    corpus = "\n\n".join(f"[page {i}] {p['title']}\n{p['markdown']}" for i, p in enumerate(pages))
    gaps = []
    if selfq:
        verdict = examiner(run, "Here are web pages and a student's answers. For each answer say whether the pages "
                          "show it is correct, wrong, or not covered. JSON list of {\"i\": index, \"verdict\": "
                          "\"correct\"|\"wrong\"|\"not_covered\", \"fix\": short correct answer or null}.\n\n"
                          f"PAGES:\n{corpus}\n\nSTUDENT:\n{json.dumps(selfq, ensure_ascii=False)}", kind="gapcheck")
        try:
            gaps = parse_json(verdict)
        except ValueError:
            gaps = []
    run.save("explore.json", {"topic": topic, "self_quiz": selfq, "gaps": gaps, "queries": queries,
                              "pages": [{k: p[k] for k in ("url", "title", "query")} | {"chars": len(p["markdown"])}
                                        for p in pages]})
    run.save("pages.json", pages)
    run.log("explore", self_quiz=len(selfq), wrong=sum(g.get("verdict") == "wrong" for g in gaps),
            not_covered=sum(g.get("verdict") == "not_covered" for g in gaps), pages=len(pages),
            chars=sum(len(p["markdown"]) for p in pages))


# ---------------------------------------------------------------- 2. examiner questions
def questions(run: Run, topic: str, n_val: int = 6, n_test: int = 8):
    """The examiner writes questions PER PAGE, split into validation and test, plus an old-knowledge set.
    Per-page sets let notes be compared within a page (same coverage, different study strategy)."""
    pages = run.load("pages.json")
    val, test = [], []
    for i, p in enumerate(pages):
        n = n_val + n_test
        qs = parse_json(examiner(run, f"""You write exam questions to test whether a student LEARNED the page below, studied
earlier and now taken away (closed book). Topic: {topic}.
Write {n} questions with SHORT checkable answers (a name, number, date or short phrase), each answerable from the page:
about half "recall" (a fact asked in different words than the page), a quarter "reverse" (the fact asked backwards),
a quarter "use" (apply the page's information to a small new case).
Every question must be about the SUBSTANCE (who did what, results, claims, methods, dates, reactions), never about
the web page itself (titles, ads, URLs, read times), never pure arithmetic, and never answerable by someone who
knows everything up to 2024 but has NOT read the page. Do not copy sentences. All {n} questions must be different facts.
JSON list of {{"q":..., "a":..., "type":...}}.

PAGE:
{p['markdown']}""", kind="questions"))
        qs = [dict(q, page=i) for q in qs if isinstance(q, dict) and q.get("q") and q.get("a")]
        random.Random(i).shuffle(qs)
        val += qs[:n_val]; test += qs[n_val:n_val + n_test]
    old = parse_json(examiner(run, "Write 20 general-knowledge questions with short unambiguous answers that any "
                              "educated person knew before 2024 (science, geography, history, maths). Mix of easy and "
                              "medium. JSON list of {\"q\":..., \"a\":...}.", kind="oldknow"))
    run.save("questions.json", {"val": val, "test": test, "old": old})
    types = {}
    for q in test:
        types[q.get("type", "?")] = types.get(q.get("type", "?"), 0) + 1
    run.log("questions", val=len(val), test=len(test), old=len(old), test_types=types)


# ---------------------------------------------------------------- 3. study
STRATEGY_PROMPT = """You will study the document below so that you remember it and can USE it later without seeing it.
First list 3 different study strategies that suit THIS document (e.g. explain key facts in your own words, write
question-answer flashcards, connect it to things you already know, work through an example, a timeline).
Write exactly 3 lines, one strategy per line, each a short concrete instruction about THIS document. No numbering.

DOCUMENT:
{doc}"""
APPLY_PROMPT = """Apply this study strategy to the document and write the result as study notes for yourself.
Be specific: keep every name, number and date exact. Strategy: {strategy}

DOCUMENT:
{doc}"""


def study(run: Run, L: Learner):
    pages = run.load("pages.json")
    notes = []
    strat_replies = L.chat([STRATEGY_PROMPT.format(doc=p["markdown"]) for p in pages], max_new_tokens=200)
    for i, (p, sr) in enumerate(zip(pages, strat_replies)):
        strategies = [l.strip(" -*0123456789.)\t") for l in sr.splitlines()]
        strategies = [x for x in dict.fromkeys(strategies) if len(x) > 12 and not x.lower().startswith("strategy")][:3]
        strategies = strategies or ["explain the key facts in your own words", "write question-answer flashcards",
                                    "connect it to what you already know"]
        outs = L.chat([APPLY_PROMPT.format(strategy=s, doc=p["markdown"]) for s in strategies], max_new_tokens=700,
                      temperature=0.7)
        notes += [{"page": i, "strategy": s, "text": o} for s, o in zip(strategies, outs)]
    run.save("notes.json", notes)
    run.log("study", notes=len(notes), chars=sum(len(n["text"]) for n in notes),
            strategies=sorted({n["strategy"][:40] for n in notes})[:6])


# ---------------------------------------------------------------- 4. learn
def learn(run: Run, name: str, texts: list[str], epochs: int = 10, lr: float = 3e-4, packing: bool = False):
    """LoRA on plain text (next-token loss). Saves runs/<run>/adapters/<name>."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from loop.common import LEARNER_PATH

    out = str(run.path(f"adapters/{name}"))
    tok = AutoTokenizer.from_pretrained(LEARNER_PATH)
    model = AutoModelForCausalLM.from_pretrained(LEARNER_PATH, torch_dtype=torch.bfloat16, device_map="cuda")
    cfg = SFTConfig(output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=1, gradient_accumulation_steps=1,
                    learning_rate=lr, lr_scheduler_type="cosine", warmup_ratio=0.05, max_length=1024, packing=packing, packing_strategy="wrapped",
                    gradient_checkpointing=True, bf16=True, logging_steps=5, save_strategy="no", report_to=[],
                    dataset_text_field="text")
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    tr = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list([{"text": t} for t in texts]),
                    processing_class=tok, peft_config=lora)
    res = tr.train()
    tr.save_model(out)
    n_tok = sum(len(tok(t)["input_ids"]) for t in texts)
    run.log("learn", adapter=name, docs=len(texts), tokens=n_tok, epochs=epochs, loss=round(res.training_loss, 3))
    del tr, model; gc.collect(); torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- 5. test
ANSWER_SYS = "Answer with only the short answer (a name, number, date or short phrase). No explanation."


def answer(L: Learner, qs: list[dict], context: str | None = None) -> list[str]:
    prompts = [(f"Notes:\n{context}\n\nQuestion: {q['q']}" if context else q["q"]) for q in qs]
    # long contexts on an 8 GB card: small batches
    return L.chat(prompts, max_new_tokens=48, system=ANSWER_SYS, batch_size=(1 if context and len(context) > 8000 else 8))


def judge(run: Run, qs: list[dict], preds: list[str]) -> list[bool]:
    """Rule match first; the examiner decides only the ones the rule rejects (cached)."""
    rule = [match(p, q["a"]) for q, p in zip(qs, preds)]
    todo = [i for i, ok in enumerate(rule) if not ok]
    if todo:
        items = [{"i": i, "question": qs[i]["q"], "gold": qs[i]["a"], "student": preds[i]} for i in todo]
        try:
            v = parse_json(examiner(run, "For each item, is the student's answer the same answer as the gold one "
                                   "(same meaning, possibly different wording)? Be strict: a different name, term, or number is NOT the same, even if "
                                   "similar (e.g. 'Almost-Riemann' is not 'Quasi-Riemann'). JSON list of {\"i\":..., "
                                   "\"same\": true|false}.\n" + json.dumps(items, ensure_ascii=False), kind="judge"))
            for x in v:
                if x.get("same") is True and isinstance(x.get("i"), int) and 0 <= x["i"] < len(rule):
                    rule[x["i"]] = True
        except ValueError:
            pass
    return rule


def score(run: Run, label: str, L: Learner, Q: dict, context: str | None = None):
    res = {}
    for split in ("test", "old"):
        qs = Q[split]
        preds = answer(L, qs, context if split == "test" else None)
        ok = judge(run, qs, preds)
        res[split] = round(sum(ok) / len(ok), 3)
        if split == "test":
            types = {}
            for q, o in zip(qs, ok):
                types.setdefault(q.get("type", "?"), []).append(o)
            res["by_type"] = {t: f"{sum(v)}/{len(v)}" for t, v in types.items()}
            run.save(f"answers/{label}.json", [{"q": q["q"], "gold": q["a"], "pred": p, "ok": o, "type": q.get("type")}
                                              for q, p, o in zip(qs, preds, ok)])
    run.log("test", condition=label, **res)
    return res


# ---------------------------------------------------------------- 6. learn to learn (one round)
def rank_notes(run: Run, L: Learner, notes: list[dict], val: list[dict]) -> list[float]:
    """Score each note by how many of ITS OWN PAGE's validation questions the frozen model answers with only that
    note in context. Notes are then compared only with other notes about the same page."""
    scores = []
    for n in notes:
        vq = [q for q in val if q.get("page") == n["page"]]
        ok = judge(run, vq, answer(L, vq, n["text"])) if vq else []
        scores.append(sum(ok) / len(ok) if ok else 0.0)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", default="explore,questions,study,learn,test,l2l")
    a = ap.parse_args()
    run, steps = Run(a.run), a.steps.split(",")

    L = Learner()
    if "explore" in steps and not run.load("pages.json"):
        explore(run, a.topic, L)
    if "questions" in steps and not run.load("questions.json"):
        questions(run, a.topic)
    if "study" in steps and not run.load("notes.json"):
        study(run, L)
    Q, pages, notes = run.load("questions.json"), run.load("pages.json"), run.load("notes.json")
    leak = [q["q"] for q in Q["test"] + Q["val"] if any(q["q"].lower()[:60] in n["text"].lower() for n in (notes or []))]
    run.log("check", questions_copied_into_notes=len(leak))

    results = run.load("results.json") or {}
    if "test" in steps:
        if "base" not in results:
            results["base"] = score(run, "base", L, Q)
        if "open_book_notes" not in results:   # upper bound: notes in context (truncated to fit)
            results["open_book_notes"] = score(run, "open_book_notes", L, Q,
                                               "\n\n".join(n["text"] for n in notes)[:24000])
        run.save("results.json", results)
    del L; gc.collect()

    if "learn" in steps:
        if not run.path("adapters/raw/adapter_config.json").exists():
            learn(run, "raw", [p["markdown"] for p in pages])
        if not run.path("adapters/notes/adapter_config.json").exists():
            learn(run, "notes", [n["text"] for n in notes])
    if "test" in steps:
        for name in ("raw", "notes"):
            if name not in results:
                results[name] = score(run, name, Learner(str(run.path(f"adapters/{name}"))), Q)
                run.save("results.json", results)
                gc.collect()

    if "l2l" in steps and "notes_best_per_page" not in results:
        L = Learner()
        sc = rank_notes(run, L, notes, Q["val"])
        del L; gc.collect()
        rng = random.Random(1)
        best, rnd = [], []
        for pg in sorted({n["page"] for n in notes}):
            idx = [i for i, n in enumerate(notes) if n["page"] == pg]
            best.append(max(idx, key=lambda i: (sc[i], -i)))
            rnd.append(rng.choice(idx))
        run.save("note_scores.json", [{"i": i, "page": notes[i]["page"], "score": sc[i], "strategy": notes[i]["strategy"],
                                       "picked": i in best, "random": i in rnd} for i in range(len(notes))])
        run.log("l2l", picked_same_as_random=sum(b == r for b, r in zip(best, rnd)), pages=len(best),
                score_spread=[sorted({round(sc[i], 2) for i, n in enumerate(notes) if n["page"] == pg})
                              for pg in sorted({n["page"] for n in notes})])
        learn(run, "notes_best_per_page", [notes[i]["text"] for i in best])
        learn(run, "notes_random_per_page", [notes[i]["text"] for i in rnd])
        for name in ("notes_best_per_page", "notes_random_per_page"):
            results[name] = score(run, name, Learner(str(run.path(f"adapters/{name}"))), Q)
            run.save("results.json", results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
