"""Replay set v2: the base model's own answers to 120 distinct general prompts, generated on Tinker (free).

M0-M0c replayed 32 prompts over 300 times, and those long answers were 64% of the training tokens. v2 uses
80 UltraChat instructions (train_sft, the dataset in Halo's own SFT examples) and 40 GSM8K math problems (train split; never a
benchmark test split) (the judges' general
check covers instruction following, knowledge and math); modal_m0.py variant "d" caps replay at 20% of tokens.
Adds "replay_rows" to runs/m0/inputs.json.  Run: .venv/bin/python -m loop.replay_gen
"""
from datasets import load_dataset

from loop.common import Run
from loop.tinker_gen import Tinker


def prompts() -> list[str]:
    chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    out = []
    for r in chat:
        p = r["prompt"].strip()
        if 30 < len(p) < 600:
            out.append(p)
        if len(out) == 80:
            break
    math = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    for i, r in enumerate(math):
        out.append(r["question"].strip() + "\nShow brief working, then the final answer.")
        if i == 39:
            break
    return out


def main():
    run = Run("replay-v2")
    ps = prompts()
    answers = Tinker(run).think(ps, max_new=350, think=300, temperature=0.0)
    rows = [{"q": p, "a": a} for p, a in zip(ps, answers) if a and len(a) > 20]
    run.save("replay.json", rows)
    m0 = Run("m0")
    inputs = m0.load("inputs.json")
    inputs["replay_rows"] = rows
    m0.save("inputs.json", inputs)
    run.log("replay_v2", prompts=len(ps), kept=len(rows), chars=sum(len(r["a"]) for r in rows))


if __name__ == "__main__":
    main()
