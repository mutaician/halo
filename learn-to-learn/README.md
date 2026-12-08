# learn-to-learn

**A small model that goes online, learns what it doesn't know, and keeps it after the internet is gone.**

Our entry for the White Circle **Halo** post-training competition (Best Inkling post-training track).

Small models usually run sealed off from the internet. Today they get new information through RAG or search tools, which disappear when the connection does. We post-train **Inkling-2-Mini** to do the whole loop itself:
- find its own knowledge gaps;
- search and read the web;
- write its own study material;
- learn it into its weights with Halo;
- get better at *how* it studies.

Afterwards, offline and with nothing to retrieve, it still knows the information and can use it. **The target is improvement, not memorisation:** we test with questions in new wording, reversed facts and applications, and we check that old knowledge isn't lost.

## The loop
```
  1 EXPLORE ──► 2 STUDY ──► 3 LEARN ──► 4 TEST (offline) ──► 5 LEARN TO LEARN
  self-quiz,   the learner  LoRA on its  closed-book,         keep the study habits
  find gaps,   writes notes own study    new wording,         that raised the score;
  search and   + practice   material +   reverse, use;        failed topics go back
  read the web questions    replay       old knowledge kept   to 1
```
**Roles:**
- The **Learner** (the model being improved) makes every learning decision.
- The **Examiner** (DeepSeek-V4.1-Flash on Baseten) only *measures*: it writes the held-out questions and marks the answers. It never writes training data, which would make this distillation rather than self-improvement.

## Results so far: local smoke tests on Qwen3-1.7B (one RTX 5060, 8 GB)
Three topics from late 2026 that the model can't already know:
- an AI-assisted Riemann-hypothesis result;
- the 2026 World Cup;
- the 2026 Nobel Prize in Medicine.

5 web pages per topic. Test sets of 80–100 Examiner-written questions per topic, never seen during study.

**1. What the model trains on matters most.** All conditions train on the same number of tokens. Closed-book test accuracy:

| The learner trains on… | Riemann | World Cup | Nobel | Mean |
|---|---|---|---|---|
| nothing (base model) | 5 | 15 | 10 | 10% |
| the raw web pages | 10 | 13.8 | 18 | 14% |
| its own study notes | 16 | 22.5 | 36 | 25% |
| **its own practice questions** | **34** | **42.5** | **53** | **43%** |

Old-knowledge accuracy stays at 90–95% with replay. None of the learner's own practice questions match an Examiner test question.

This matches *Physics of Language Models 3.1*: facts read as prose are stored but can't be retrieved. Practising recall makes them usable.

**2. Fine-grained "learning to learn" has no signal yet at this scale:**
- Ranking single notes by how much they help (a SEAL-style probe): the best-ranked half does no better than a random half.
- A menu of 8 study strategies, scored per topic and transferred to a held-out topic: the top 3 does no better than all 8 used equally (23 vs 24, 33.8 vs 33.8, 34 vs 39).

With 30 validation questions, the noise (about ±12 points on a difference) is bigger than the effects. The levers that matter are **format** (practice questions) and **volume**.

Details, including per-question answers: `runs/*/results.json`, `runs/*/answers/`, `runs/menu-summary/summary.json`.

**3. Inkling-2-Mini locally (inference only, Ollama).**
- Our prompts work on it unchanged.
- It doesn't know these 2026 events either, so a gain after training would come from learning.
- Its chat template defaults to high reasoning effort. Without a cap, it reasons indefinitely on facts it doesn't know, so every call uses effort 0.2 plus budget forcing (`loop/inkling_s2.py`).

## Next
- **H4, self-test and re-study:** after learning, the learner quizzes itself with practice questions it held back, writes new material only for the facts it missed, and learns again. That is per-fact feedback with no Examiner labels.
- **M0:** the loop on Inkling-2-Mini with Halo's one-GPU LoRA recipe on a Modal H200.
- **M1:** 30 training topics and 10 held-out topics, to test whether the study policy transfers.

See [`PLAN.md`](PLAN.md).

## Layout
```
loop/common.py      Run (disk cache, logs), Learner (HF + LoRA), Examiner (Baseten), Firecrawl search
loop/smoke.py       explore → questions → study → learn → test, one topic
loop/qa.py          big exams; notes vs practice questions at equal tokens
loop/scale.py       scaled study (10 strategies per page), replay
loop/probe.py       SEAL-style per-note probe
loop/menu.py        strategy menu + leave-one-topic-out transfer
loop/inkling_s2.py  Inkling-2-Mini locally via Ollama, budget-forced reasoning
runs/               scores, logs, exams and answers (scraped pages and weights are not committed)
```

## Run
```bash
uv sync                                   # Python 3.12, CUDA 12.8
cp .env.example .env                      # FIRECRAWL_API_KEY, BASETEN_API_KEY
.venv/bin/python -m loop.smoke --topic "2026 Nobel Prize in Medicine" --run smoke-nobel   # explore, exams, study, learn, test
.venv/bin/python -m loop.qa --src smoke-nobel --run qa-nobel --topic "2026 Nobel Prize in Medicine"
.venv/bin/python -m loop.menu             # strategy menu on the three qa-* runs
```
