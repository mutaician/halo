"""Base-model Inkling-2-Mini generation on Tinker's free tier (OpenAI-compatible endpoint), so the H200 only trains.

Raw completions in the release's own chat format, with the same budget forcing as modal_m0.py: reason for at most
`think` tokens, close the reasoning if it is still open, then the answer. Every call is cached under runs/<run>/cache.

  .venv/bin/python -m loop.tinker_gen parity     # base exam on Tinker vs the H200 base exam (same prompts)
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from loop.common import Run

URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
EFFORT = 0.2
END = "<|end_message|>"
WORKERS = 16


class Tinker:
    def __init__(self, run: Run):
        from openai import OpenAI
        self.run = run
        self.client = OpenAI(base_url=URL, api_key=os.environ["TINKER_API_KEY"], timeout=900, max_retries=10)

    def complete(self, prompt: str, max_tokens: int, temperature: float, salt: str = "") -> dict:
        def call():
            for attempt in range(8):
                try:
                    r = self.client.completions.create(model=MODEL, prompt=prompt, max_tokens=max_tokens,
                                                       temperature=temperature, stop=[END])
                    ch = r.choices[0]
                    return {"text": ch.text or "", "finish": ch.finish_reason}
                except Exception as e:   # throttling on the free tier: back off and retry
                    if attempt == 7:
                        raise
                    time.sleep(5 * (attempt + 1))
        return self.run.cached("tinker", f"{MODEL}|{max_tokens}|{temperature}{salt}\n{prompt}", call)

    def think(self, prompts: list[str], max_new: int, think: int, temperature: float = 0.7,
              system: str | None = None, salt: str = "") -> list[str]:
        """`salt` makes repeated samples of the same prompt distinct cache entries (sampling K candidates)."""
        """Same text as modal_m0.Gen.think: effort 0.2, reasoning capped at `think` tokens, then the answer."""
        sys_msg = f"<|message_system|><|content_text|>{system}<|end_message|>" if system else ""

        def one(p):
            head = (sys_msg + f"<|message_system|><|content_text|>Thinking effort level: {EFFORT}<|end_message|>"
                    f"<|message_user|><|content_text|>{p}<|end_message|><|message_model|><|content_thinking|>")
            r = self.complete(head, think, temperature, salt)
            closed = r["finish"] == "stop" or END in r["text"]   # the endpoint does not always honour `stop`
            tail = (head + r["text"].split(END)[0].strip() + ("" if closed else "\nTime is up; write it now.")
                    + "<|end_message|><|message_model|><|content_text|>")
            out = self.complete(tail, max_new, temperature, salt)["text"].split(END)[0]
            return out.split("<|content_model_end_sampling|>")[0].strip()

        with ThreadPoolExecutor(WORKERS) as ex:
            return list(ex.map(one, prompts))


def parity():
    """Base exam on Tinker with the H200 base exam's exact prompts; marks both and compares."""
    import json
    from loop.smoke import judge
    run = Run("tinker-parity")
    inputs = Run("m0").load("inputs.json")
    h200 = json.loads((Run("m0").dir / "remote/m0/base_answers.json").read_text())
    T = Tinker(run)
    res = {}
    for t, d in inputs["topics"].items():
        for split in ("test", "old"):
            qs = d[split]
            t0 = time.time()
            preds = T.think([q["q"] for q in qs], max_new=48, think=300, temperature=0.0, system=inputs["answer_sys"])
            ok_t = judge(run, qs, preds)
            ok_h = judge(run, qs, h200[t][split])
            res[f"{t}_{split}"] = {"tinker": round(sum(ok_t) / len(ok_t), 3), "h200": round(sum(ok_h) / len(ok_h), 3),
                                   "agree": round(sum(a == b for a, b in zip(ok_t, ok_h)) / len(qs), 3),
                                   "secs": round(time.time() - t0)}
            run.save(f"answers/{t}_{split}.json", [{"q": q["q"], "gold": q["a"], "tinker": p, "h200": h, "ok_tinker": a,
                                                   "ok_h200": b} for q, p, h, a, b in zip(qs, preds, h200[t][split], ok_t, ok_h)])
            run.log("parity", key=f"{t}_{split}", **res[f"{t}_{split}"])
    run.save("results.json", res)


if __name__ == "__main__":
    {"parity": parity}[sys.argv[1]]()
