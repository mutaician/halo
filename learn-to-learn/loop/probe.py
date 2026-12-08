"""Fix 2 (the learn-to-learn signal, SEAL-style): score each note by TRAINING on it, not by reading it.

For each note: a fresh small LoRA learns that note's own practice questions (a few steps), then the model answers
its page's validation questions closed-book. Score = validation correct after training minus before.
Then: best half of notes per page vs a random half (same tokens, practice-question format, with replay),
scored on the big test set.

Usage (from halo/): .venv/bin/python -m loop.probe --src qa-riemann --run probe-riemann
"""
import argparse
import gc
import random
import shutil

import torch

from loop.common import Learner, Run
from loop.qa import chat_text
from loop.scale import budget, with_replay
from loop.smoke import answer, judge, learn, score

PROBE_STEPS = 30
PROBE_LR = 3e-4


def probe_scores(run: Run, notes: list[dict], qa: list[dict], val: list[dict]) -> list[float]:
    from peft import LoraConfig, get_peft_model
    L = Learner()
    tok = L.tok
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    base_ok = {}
    for pg in sorted({n["page"] for n in notes}):
        vq = [q for q in val if q["page"] == pg]
        base_ok[pg] = sum(judge(run, vq, answer(L, vq)))
    model = get_peft_model(L.model, cfg, adapter_name="probe")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    tok.padding_side = "right"
    scores = []
    for ni, n in enumerate(notes):
        pairs = [x for x in qa if x.get("note") == ni]
        vq = [q for q in val if q["page"] == n["page"]]
        if not pairs or not vq:
            scores.append(0.0); continue
        for m in model.modules():                      # fresh LoRA for every note
            if hasattr(m, "reset_lora_parameters") and "probe" in getattr(m, "lora_A", {}):
                m.reset_lora_parameters("probe", True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=PROBE_LR)
        enc = tok([chat_text(tok, x["q"], x["a"]) for x in pairs], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to("cuda")
        labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        model.train()
        for _ in range(PROBE_STEPS):
            loss = model(**enc, labels=labels).loss
            loss.backward(); opt.step(); opt.zero_grad()
        model.eval(); tok.padding_side = "left"
        L.model = model
        ok = sum(judge(run, vq, answer(L, vq)))
        tok.padding_side = "right"
        scores.append((ok - base_ok[n["page"]]) / len(vq))
        if ni % 10 == 0:
            run.log("probe", note=ni, of=len(notes), gain=round(scores[-1], 2), loss=round(loss.item(), 3))
        del opt
    del model, L; gc.collect(); torch.cuda.empty_cache()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    src, run = Run(a.src), Run(a.run)
    for f in ("pages.json", "questions.json", "notes.json", "replay.json", "qa.json"):
        if not (run.dir / f).exists():
            shutil.copy(src.dir / f, run.dir / f)
    for f in src.dir.glob("cache/*.json"):
        if not (run.dir / "cache" / f.name).exists():
            shutil.copy(f, run.dir / "cache" / f.name)
    Q, notes, rep = run.load("questions.json"), run.load("notes.json"), run.load("replay.json")
    qa = run.load("qa.json")
    if "note" not in qa[0]:      # older qa.json has no note ids: regenerate (both arms below use the same set)
        from loop.qa import make_qa
        (run.dir / "qa.json").unlink()
        L = Learner(); qa = make_qa(run, L, notes); del L; gc.collect(); torch.cuda.empty_cache()
        run.log("qa", pairs=len(qa))

    if not run.load("probe_scores.json"):
        run.save("probe_scores.json", probe_scores(run, notes, qa, Q["val"]))
    sc = run.load("probe_scores.json")

    best, rnd = [], []
    for pg in sorted({n["page"] for n in notes}):
        idx = [i for i, n in enumerate(notes) if n["page"] == pg]
        rng = random.Random(pg)
        best += sorted(idx, key=lambda i: (-sc[i], rng.random()))[:len(idx) // 2]
        rnd += random.Random(100 + pg).sample(idx, len(idx) // 2)
    run.log("rank", overlap=len(set(best) & set(rnd)), half=len(best),
            gain_best=round(sum(sc[i] for i in best) / len(best), 3),
            gain_random=round(sum(sc[i] for i in rnd) / len(rnd), 3),
            notes_with_positive_gain=sum(s > 0 for s in sc))

    from transformers import AutoTokenizer
    from loop.common import LEARNER_PATH
    tok = AutoTokenizer.from_pretrained(LEARNER_PATH)
    qa_tokens = sum(len(tok(chat_text(tok, x["q"], x["a"]))["input_ids"]) for x in qa) // 2
    results = run.load("results.json") or {}
    for name, idx in (("qa_best_half", best), ("qa_random_half", rnd)):
        if name in results:
            continue
        s = set(idx)
        texts = [chat_text(tok, x["q"], x["a"]) for x in qa if x["note"] in s]
        texts = budget(texts, tok, qa_tokens, random.Random(7))
        learn(run, name, with_replay(texts, rep, tok, random.Random(5)), epochs=3, packing=True)
        results[name] = score(run, name, Learner(str(run.path(f"adapters/{name}"))), Q)
        run.save("results.json", results)
        gc.collect()
        shutil.rmtree(run.path(f"adapters/{name}"), ignore_errors=True)


if __name__ == "__main__":
    main()
