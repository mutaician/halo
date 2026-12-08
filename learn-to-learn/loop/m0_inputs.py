"""Pack everything M0 needs into runs/m0/inputs.json: pages, exams, and the prompts the learner uses.

M0 runs on Modal (modal_m0.py) with no access to this repo's Python environment, so the prompts are rendered here.
The pages and exams are the same as the Qwen runs (runs/qa-*), so Inkling and Qwen are scored on the same questions.
inputs.json holds scraped pages: it is git-ignored.  Run: .venv/bin/python -m loop.m0_inputs
"""
import json

from loop.common import Run
from loop.menu import MENU, TOPICS
from loop.qa import QA_PROMPT
from loop.scale import REPLAY_PROMPTS
from loop.smoke import ANSWER_SYS, APPLY_PROMPT


def main():
    topics = {}
    for t, src in TOPICS.items():
        s = Run(src)
        pages, Q = s.load("pages.json"), s.load("questions.json")
        topics[t] = {
            "note_prompts": [{"page": i, "strategy": k, "prompt": APPLY_PROMPT.format(strategy=v, doc=p["markdown"])}
                             for i, p in enumerate(pages) for k, v in MENU.items()],
            "test": Q["test"], "old": Q["old"],
        }
    out = {"topics": topics, "qa_prompt": QA_PROMPT, "answer_sys": ANSWER_SYS, "replay_prompts": REPLAY_PROMPTS}
    Run("m0").save("inputs.json", out)
    print({t: {k: len(v) for k, v in d.items()} for t, d in topics.items()})


if __name__ == "__main__":
    main()
