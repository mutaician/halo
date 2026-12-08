"""S2: Inkling-2-Mini locally (Ollama, IQ4_XS GGUF) on the same prompts and exams as the Qwen smoke tests.

1. format check: Inkling writes study notes + practice questions for 2 pages (do our prompts work on it?)
2. closed-book baseline: 30 sampled test + all old questions of each topic (compare with Qwen's 5-15% base)
3. (open-book ceiling: moved to M0, too slow here; open_book() kept for reuse)

Every model call is cached in runs/inkling-s2/cache, so a crash or restart resumes where it stopped.
Inference only: Inkling LoRA training needs the H200 (M0). Run: .venv/bin/python -m loop.inkling_s2
"""
import json
import random
import time

import requests

from loop.common import Run
from loop.qa import QA_PROMPT
from loop.smoke import ANSWER_SYS, APPLY_PROMPT, STRATEGY_PROMPT, judge

OLLAMA = "http://localhost:11434/api/generate"
MODEL = "inkling"
OPTS = {"num_ctx": 4096, "num_batch": 128}   # 8 GB card: larger context/batch runs out of GPU memory
EFFORT = 0.2                                 # the chat template defaults to 0.9; Ollama's think=false does not change it
TOPICS = {"riemann": "qa-riemann", "worldcup": "qa-worldcup", "nobelmed": "qa-nobelmed"}
N_TEST = 30                                  # sampled test questions per topic (about 40 s each on this laptop)


class Inkling:
    """Raw prompts in Inkling's chat format with budget forcing: reason for at most `think` tokens, then the
    reasoning is closed and the model must answer. Without the cap, unknown facts make it reason past any limit."""

    def __init__(self, run: Run):
        self.run, self.stats = run, []

    def gen(self, prompt: str, n: int, temperature: float) -> dict:
        r = requests.post(OLLAMA, timeout=1800, json={"model": MODEL, "prompt": prompt, "raw": True, "stream": False,
                                                       "options": dict(OPTS, num_predict=n, temperature=temperature)}).json()
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def one(self, prompt: str, max_new_tokens: int, temperature: float, system: str | None, think: int) -> str:
        head = (f"<|message_system|><|content_text|>{system}<|end_message|>" if system else "") + \
               f"<|message_system|><|content_text|>Thinking effort level: {EFFORT}<|end_message|>" \
               f"<|message_user|><|content_text|>{prompt}<|end_message|><|message_model|><|content_thinking|>"
        key = json.dumps([head, max_new_tokens, temperature, think])

        def call():
            t = time.time()
            r1 = self.gen(head, think, temperature)
            r2 = self.gen(head + r1["response"] + "\nTime is up; give my best answer now.<|end_message|>"
                          "<|message_model|><|content_text|>", max_new_tokens, temperature)
            return {"content": r2["response"], "thinking_chars": len(r1["response"]), "forced": r1.get("done_reason") == "length",
                    "eval": r1.get("eval_count", 0) + r2.get("eval_count", 0), "prompt": r1.get("prompt_eval_count"),
                    "secs": round(time.time() - t, 1)}

        out = self.run.cached("inkling-raw", key, call)
        self.stats.append(out)
        return out["content"].strip()

    def chat(self, prompts, max_new_tokens=512, temperature=0.0, system=None, think=300, **_):
        return [self.one(p, max_new_tokens, temperature, system, think) for p in prompts]


def speed(stats):
    s = [x for x in stats if x.get("eval")]
    secs = sum(x["secs"] for x in s) or 1
    return {"calls": len(s), "gen_tokens": sum(x["eval"] for x in s), "secs": round(secs),
            "tok_per_s_wall": round(sum(x["eval"] for x in s) / secs, 2),
            "empty_answers": sum(1 for x in stats if not x["content"].strip()),
            "forced": sum(1 for x in stats if x.get("forced"))}


def format_check(run: Run, L: Inkling):
    pages = Run(TOPICS["nobelmed"]).load("pages.json")[:1]
    out = []
    for i, p in enumerate(pages):
        strat = L.chat([STRATEGY_PROMPT.format(doc=p["markdown"])], max_new_tokens=200, think=600)[0]
        strategies = [l.strip(" -*0123456789.)\t") for l in strat.splitlines() if len(l.strip()) > 12][:3]
        notes = L.chat([APPLY_PROMPT.format(strategy=s, doc=p["markdown"]) for s in strategies], max_new_tokens=700,
                       temperature=0.7, think=600)
        qa_replies = L.chat([QA_PROMPT.format(note=n) for n in notes], max_new_tokens=600, temperature=0.7, think=600)
        n_qa = sum(1 for r in qa_replies for l in r.splitlines() if "||" in l and "Q:" in l and "A:" in l)
        out.append({"page": i, "strategies": strategies, "note_chars": [len(n) for n in notes], "qa_pairs": n_qa,
                    "sample_note": notes[0][:800] if notes else "", "sample_qa": qa_replies[0][:800] if qa_replies else ""})
        run.log("format_check", page=i, strategies=len(strategies), qa_pairs=n_qa, **speed(L.stats))
    run.save("format_check.json", out)


def closed_book(run: Run, L: Inkling, topic: str):
    Q = Run(TOPICS[topic]).load("questions.json")
    res = {}
    for split in ("test", "old"):
        qs = random.Random(0).sample(Q[split], N_TEST) if split == "test" else Q[split]
        preds = L.chat([q["q"] for q in qs], max_new_tokens=48, system=ANSWER_SYS)
        ok = judge(run, qs, preds)
        res[split] = round(sum(ok) / len(ok), 3)
        run.save(f"answers/{topic}_closed_{split}.json",
                 [{"q": q["q"], "gold": q["a"], "pred": p, "ok": o, "type": q.get("type")} for q, p, o in zip(qs, preds, ok)])
    run.log("closed_book", topic=topic, **res, **speed(L.stats))
    return res


def open_book(run: Run, L: Inkling, topic: str):
    Q, pages = Run(TOPICS[topic]).load("questions.json"), Run(TOPICS[topic]).load("pages.json")
    qs = sorted(Q["test"], key=lambda q: q["page"])    # same page back to back: Ollama reuses the cached prefix
    preds = L.chat([f"Notes:\n{pages[q['page']]['markdown']}\n\nQuestion: {q['q']}" for q in qs], max_new_tokens=48,
                   system=ANSWER_SYS)
    ok = judge(run, qs, preds)
    acc = round(sum(ok) / len(ok), 3)
    run.save(f"answers/{topic}_open_test.json",
             [{"q": q["q"], "gold": q["a"], "pred": p, "ok": o} for q, p, o in zip(qs, preds, ok)])
    run.log("open_book", topic=topic, test=acc, **speed(L.stats))
    return acc


def main():
    run = Run("inkling-s2")
    L = Inkling(run)
    results = run.load("results.json") or {}
    format_check(run, L)
    for t in TOPICS:
        results[f"closed_{t}"] = closed_book(run, L, t)
        run.save("results.json", results)
    results["speed"] = speed(L.stats)
    run.save("results.json", results)
    run.log("done", **results["speed"])


if __name__ == "__main__":
    main()
