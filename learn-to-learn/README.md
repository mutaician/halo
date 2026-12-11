# learn-to-learn

**Inkling-2-Mini reads the web, studies it into its weights with Halo, answers offline, and starts learning how to study.**

Our entry for the White Circle Halo Competition, track `ft-inkling`. The story, results and limits are in
[WRITEUP.md](WRITEUP.md); the submission is described in `competition/SUBMISSION.md` and
`competition/submission.yaml` at the root of this repository.

| Offline exam, 126 vetted questions on three 2026 topics, 3 seeds | Base | Studied |
|---|---|---|
| New facts | 15.9% | **59.8%** |
| Reverse questions (given the answer, name the subject) | 6.2% | **60.5%** |
| Old general knowledge | 99.2% | 97.6% |

## Run it

From the root of the repository, in the Halo 1.3.0 image, on one H200:

```bash
# train (about 13 minutes)
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py learn-to-learn/configs/inkling2-mini-studies-the-web.yaml
# evaluate offline, 3 seeds (no API key)
python learn-to-learn/eval/eval.py --adapter mutaician/inkling2-mini-studies-the-web
python learn-to-learn/eval/eval.py          # the base model
```

## What is where

| Path | What |
|---|---|
| `configs/inkling2-mini-studies-the-web.yaml` | The Halo config of the submitted adapter |
| `eval/eval.py`, `eval/questions.jsonl` | The offline exam and its questions; `eval/results/` holds our runs |
| `modal_m0.py` | Every GPU job, on Modal with the public Halo image: Halo SFT and offline GRPO, generation with adapters, students, the eval |
| `loop/` | The pipeline on the laptop: web reading and vetting (`vet.py`), Tinker sampling (`tinker_gen.py`), the study data (`m0_inputs.py`, `replay_gen.py`, `h4.py`), and learning to learn (`l2l*.py`) |
| `L2L.md` | The learning-to-learn design: the study policy trained on its own outcomes |
| `PLAN.md` | The original plan and its milestones, kept as a record |
| `runs/` | Results of every experiment (scraped pages, notes and weights are not committed) |

## Roles

- **The learner**, Inkling-2-Mini, makes every learning decision: what to study, how, and what to re-study.
- **The Examiner**, DeepSeek-V4.1-Flash on Baseten, only measures: it writes and marks the held-out exams and never
  writes training data. Exam questions are vetted with Firecrawl and GLM-5.4.
- **Halo** runs every training job, on Modal H200s.
