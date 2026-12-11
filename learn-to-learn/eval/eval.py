"""Offline knowledge exam for Inkling-2-Mini: does the model know what happened after its cutoff, with no retrieval?

  python learn-to-learn/eval/eval.py                                          # the base model
  python learn-to-learn/eval/eval.py --adapter mutaician/inkling2-mini-studied-news-2026   # with our adapter

One H200 (or any GPU with ~60 GB), inside the Halo image; no API key, no network beyond the Hugging Face download.

The questions (eval/questions.jsonl):
  new  126 questions on three post-cutoff 2026 topics (the 2026 FIFA World Cup, the 2026 Nobel Prize in Physiology
       or Medicine, a claimed proof of the Riemann hypothesis). Written by an independent Examiner model from news
       pages; kept only if a closed-book model with a 2024 cutoff could not answer them and an independent web
       source confirmed the answer. Types: recall, reverse (given the answer, name the subject), use (apply the
       fact to a new situation).
  old   41 general-knowledge questions, to check that studying the new facts did not displace old ones.

Answering: the model's chat template with a short-answer system prompt, reasoning capped at 300 tokens (closed if
needed), then a short answer; sampled at temperature 0.6 with the given seed.

Marking: a normalised match with the reference answer, else the base model (adapter switched off) judges whether
the answer gives the same fact. This marking agreed with an external Examiner (DeepSeek-V4.1-Flash) on 95.1% of
630 answers (it is slightly lenient, mostly on the base model's wrong answers).
"""
import argparse
import json
import re
import statistics
import time
from pathlib import Path

MODEL = "thinkingmachines/Inkling-2-Mini"
HERE = Path(__file__).resolve().parent
END = ("<|end_message|>", "<|content_model_end_sampling|>")
ANSWER_SYS = "Answer with only the short answer (a name, number, date or short phrase). No explanation."
GRADE = """A student answered a question. Does the student's answer give the same fact as the reference answer?
Ignore wording, capitalisation and extra detail; a vaguer or different fact is wrong. Reply with only YES or NO.

Question: {q}
Reference answer: {a}
Student answer: {p}"""


def clean(text: str) -> str:
    for e in END:
        text = text.split(e, 1)[0]
    return text.replace("<|endoftext|>", "").strip()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


class Model:
    def __init__(self, model: str, adapter: str | None):
        import torch
        import transformers
        self.torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(model)
        self.tok.pad_token = "<|endoftext|>"
        self.tok.padding_side = "left"
        cls = getattr(transformers, "Inkling2LoopForConditionalGeneration")
        self.model = cls.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="cuda")
        self.peft = bool(adapter)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.stop = [self.tok.convert_tokens_to_ids(e) for e in END]
        self.pad = self.tok.convert_tokens_to_ids("<|endoftext|>")

    def gen(self, texts: list[str], max_new: int, temperature: float, batch: int = 16) -> list[str]:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths share a batch
        out = [""] * len(texts)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=temperature > 0,
                                        temperature=temperature if temperature > 0 else None, top_p=None,
                                        top_k=None, eos_token_id=self.stop, pad_token_id=self.pad)
            for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
                out[i] = self.tok.decode(row, skip_special_tokens=False)
        return out

    def two_phase(self, heads: list[str], think: int, max_new: int, temperature: float) -> list[str]:
        """Reason for at most `think` tokens; if the reasoning is still open, close it; then the answer."""
        first = self.gen(heads, think, temperature)
        tails = [h + clean(r) + ("" if any(e in r for e in END) else "\nTime is up; write it now.")
                 + "<|end_message|><|message_model|><|content_text|>" for h, r in zip(heads, first)]
        return [clean(x) for x in self.gen(tails, max_new, temperature)]

    def answer(self, questions: list[str], temperature: float) -> list[str]:
        heads = [self.tok.apply_chat_template([{"role": "system", "content": ANSWER_SYS},
                                               {"role": "user", "content": q}], tokenize=False)
                 + "<|message_model|><|content_thinking|>" for q in questions]
        return self.two_phase(heads, 300, 48, temperature)

    def judge(self, prompts: list[str]) -> list[str]:
        """The base model (adapter off), effort 0.2, greedy."""
        heads = ["<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
                 f"<|message_user|><|content_text|>{p}<|end_message|><|message_model|><|content_thinking|>"
                 for p in prompts]
        if self.peft:
            with self.model.disable_adapter():
                return self.two_phase(heads, 150, 8, 0.0)
        return self.two_phase(heads, 150, 8, 0.0)


def mark(m: Model, rows: list[dict], preds: list[str]) -> list[bool]:
    ok = [bool(p) and norm(r["a"]) in norm(p) for r, p in zip(rows, preds)]
    ask = [i for i, o in enumerate(ok) if not o and preds[i]]
    verdicts = m.judge([GRADE.format(q=rows[i]["q"], a=rows[i]["a"], p=preds[i]) for i in ask])
    for i, v in zip(ask, verdicts):
        ok[i] = v.strip().upper().startswith("YES")
    return ok


def run(m: Model, rows: list[dict], seed: int, temperature: float) -> dict:
    import transformers
    transformers.set_seed(seed)
    t0 = time.time()
    preds = m.answer([r["q"] for r in rows], temperature)
    ok = mark(m, rows, preds)
    acc = lambda sel: round(sum(o for r, o in zip(rows, ok) if sel(r)) / max(1, sum(map(sel, rows))), 4)
    res = {"seed": seed, "new": acc(lambda r: r["set"] == "new"), "old": acc(lambda r: r["set"] == "old"),
           "new_by_topic": {t: acc(lambda r, t=t: r["topic"] == t and r["set"] == "new")
                            for t in sorted({r["topic"] for r in rows if r["set"] == "new"})},
           "new_by_type": {t: acc(lambda r, t=t: r["type"] == t and r["set"] == "new")
                           for t in sorted({r["type"] for r in rows if r["set"] == "new"})},
           "secs": round(time.time() - t0),
           "answers": [{"q": r["q"], "gold": r["a"], "pred": p, "ok": o} for r, p, o in zip(rows, preds, ok)]}
    print(json.dumps({k: v for k, v in res.items() if k != "answers"}), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default=None, help="a Hugging Face repo or directory holding a PEFT adapter")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--out", default="eval_result.json")
    a = ap.parse_args(argv)
    rows = [json.loads(x) for x in Path(a.questions).read_text().splitlines() if x.strip()]
    m = Model(a.model, a.adapter)
    runs = [run(m, rows, int(s), a.temperature) for s in a.seeds.split(",")]
    summary = {"model": a.model, "adapter": a.adapter, "temperature": a.temperature, "n_new": sum(r["set"] == "new" for r in rows),
               "n_old": sum(r["set"] == "old" for r in rows)}
    for k in ("new", "old"):
        v = [r[k] for r in runs]
        summary[k] = {"mean": round(statistics.mean(v), 4), "sd": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                      "per_seed": v}
    Path(a.out).write_text(json.dumps({"summary": summary, "runs": runs}, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
