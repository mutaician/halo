# A model that studies

**Inkling-2-Mini reads the web, studies it into its own weights with Halo, and answers offline — and then starts learning *how* to study.**

**[▶ See it in 6 interactive scenes](https://mutaician-a-model-that-studies.static.hf.space/explainer.html)**

> Draft of the public writeup (HF Space). Every number here is measured and comes from a file in this repo;
> the manifest (`competition/submission.yaml`) holds the same numbers.

---

## The problem: every model is frozen at its cutoff

Ask Inkling-2-Mini about the 2026 World Cup final, the 2026 Nobel Prize in Medicine, or the claimed proof of the
Riemann hypothesis, and it doesn't know. Its world stopped at its training cutoff.

The industry's answer is **retrieval**: RAG, web search, tool calls. It works, but the model never actually
*learns* anything. Every question pays again for the search, the tokens and the latency. Nothing compounds: the
millionth question about the World Cup costs what the first did. And the moment the network is gone (on a
device, in a hospital, in an air-gapped system, on a plane) the model is back in the past.

People don't work like that. We don't re-read the newspaper each time someone asks who won the final. **We study
once, and then we know.**

## What we built: a learner, not a lookup

A loop in which the model does the studying itself, and Halo writes the result into its weights:

1. **Find the gap.** The model takes a closed-book quiz on a new topic and finds what it doesn't know.
2. **Read.** It reads current web pages on the topic (Firecrawl).
3. **Write its own study material.** Question-and-answer drills, from several angles: who, what, when, and
   backwards.
4. **Learn it into the weights.** A LoRA fine-tune with Halo on one H200 (Modal), mixed with old material so it
   doesn't forget.
5. **Test itself and re-study.** Paraphrased self-tests, marked by the model itself; what it missed gets studied
   again.

Then the network is switched off, and an independent Examiner tests it on questions it never saw.

### Result: almost 4× more of the new world, offline

On post-cutoff questions that a 2024-cutoff model can't answer and that an independent source confirms (126
vetted questions on three topics; 3 seeds; no retrieval, no network):

| | Before | After studying |
|---|---|---|
| New 2026 facts | **15.9%** ± 0.8 | **59.8%** ± 0.5 |
| Old general knowledge | 99.2% | 97.6% |

Studying doesn't just store sentences. It changes what the model can *do* with the facts:

| Question type | Before | After |
|---|---|---|
| Recall ("Who coached the champions?") | 14.1% | 59.2% |
| **Reverse** (given the answer, name the subject) | 6.2% | **60.5%** (≈10×) |
| **Use** (apply the fact to a new situation) | 29.8% | 60.7% |

Retrieval finds text that looks like the question. A model that has studied can go *backwards* from an answer
(the "reversal curse" that plain fine-tuning is known for) and *apply* what it learned to a situation no page
described.

**Clean by construction.** Because the model writes its own drills, a few came out nearly identical to exam
questions. We treat that as contamination: every training row that repeats or shares an 8-word run with an exam
question is removed (136 of 4,107), the general-knowledge replay uses only benchmark *train* splits, and the
adapter is retrained from the submitted config. The pipeline scored 62% before this cleaning and 59.8% after:
the gain is the model's studying, not leakage. Anyone can reproduce it with one command.

## The bigger question: can it learn how to learn?

The loop above still has a human fingerprint on it: **we** designed the study method (short drills, several
angles, re-study what you miss). A model that will keep up with the world for years can't depend on a human
writing its study habits. This is the step that recursive self-improvement is made of: **improving the process
that improves you.**

So we removed our method and let the model discover its own:

- **The model writes its own study material**, in any form it likes, under a fixed size budget.
- **Fresh copies of the model study each candidate**, trained for real with Halo, and take a quiz the model
  wrote itself. No human, and no stronger model, says what good study material looks like.
- **The study policy is trained on its own outcomes** (in Halo: SFT on winners, then offline GRPO on every
  candidate), so the improvement lives in its weights.
- **Judged on topics it has never seen**, by an Examiner it never trains against, at an equal budget.

### What happened

| Study material on unseen topics (equal budget) | Score |
|---|---|
| No study | 10.2% |
| The raw pages | 14.7% |
| The model's own first attempt | 19.3% |
| **After one round of learning to learn** | **25.9%** |
| Our hand-designed method | 24.9% |

**In one round, from its own results alone, the model invented a way of studying as good as the one we designed**
— and it isn't ours. Where we wrote short drills, it writes fewer, fact-dense answers. Where its first plans were
vague ("avoid overclaiming"), its learned plans go straight for names, dates and numbers, and skip the page's
clutter.

### And then we found its limit, which is the most useful result

More rounds and a stronger learning rule (GRPO) didn't take it further. So we doubled the amount it could study:

| | 1× budget | 2× budget |
|---|---|---|
| Our hand-designed method | 24.9% | **39.6%** |
| The model's learned method | 25.9% | 25.4% |

The model had optimised for exactly the situation it was rewarded in. Its long answers tie at one budget, but
don't scale: the student starts answering in long sentences, sometimes with a memorised question. **A
self-improving learner gets very good at what you reward, and only that.** For anyone building systems that
improve themselves, that is the design rule: reward the learner across the scales and conditions it will
actually meet, not at one operating point.

## Why this is a start

Every piece of this loop is a lever for the next one:

- **Reward at many budgets**, so the learned method has to scale, then let it compete with ours at 2× and 4×.
- **On-policy GRPO in Halo**: the policy studies, is measured, and improves, round after round, as one
  continuous loop.
- **Choosing what to study**: today we pick the topics. Next, the model decides where its gaps matter most.
- **Learning that compounds**: a model that studies every week, keeps what it learned, and gets better at
  studying each time.

**Recursive self-improvement isn't one trick. It's a ladder: learn a fact; learn how to learn; improve the way you
learn how to learn.** This project measures the first rung robustly and the first step onto the second — and
shows exactly where the next step has to push.

---

## Reproduce

Everything is in the [`learn-to-learn/`](https://github.com/mutaician/halo/tree/work/learn-to-learn) folder of the submission repository,
[mutaician/halo](https://github.com/mutaician/halo/tree/work) (branch `work`, on the Halo competition branch; Halo
1.3.0 image, one H200):

```bash
# 1. Train: Halo LoRA SFT on the model's own study set (about 13 minutes)
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py learn-to-learn/configs/inkling2-mini-studies-the-web.yaml
# 2. Evaluate offline, base vs studied, 3 seeds each (about 15 minutes per seed, no API key)
python learn-to-learn/eval/eval.py
python learn-to-learn/eval/eval.py --adapter mutaician/inkling2-mini-studies-the-web
```

**The files:**

- Halo training config: [`configs/inkling2-mini-studies-the-web.yaml`](https://github.com/mutaician/halo/blob/work/learn-to-learn/configs/inkling2-mini-studies-the-web.yaml)
- Offline eval: [`eval/eval.py`](https://github.com/mutaician/halo/blob/work/learn-to-learn/eval/eval.py), its questions [`eval/questions.jsonl`](https://github.com/mutaician/halo/blob/work/learn-to-learn/eval/questions.jsonl),
  and our runs in [`eval/results/`](https://github.com/mutaician/halo/tree/work/learn-to-learn/eval/results)
- The pipeline that made the data: [`loop/`](https://github.com/mutaician/halo/tree/work/learn-to-learn/loop) (web reading and vetting, the model's study drills,
  self-tests and replay), with every GPU job in [`modal_m0.py`](https://github.com/mutaician/halo/blob/work/learn-to-learn/modal_m0.py)
- Learning to learn: the design in [`L2L.md`](https://github.com/mutaician/halo/blob/work/learn-to-learn/L2L.md), the code in [`loop/l2l*.py`](https://github.com/mutaician/halo/tree/work/learn-to-learn/loop), and the results in
  [`runs/l2l-eval/`](https://github.com/mutaician/halo/tree/work/learn-to-learn/runs/l2l-eval) (held-out scores, GRPO and the 2× budget test)
- The submission: [`competition/SUBMISSION.md`](https://github.com/mutaician/halo/blob/work/competition/SUBMISSION.md)
  and [`competition/submission.yaml`](https://github.com/mutaician/halo/blob/work/competition/submission.yaml)

**On Hugging Face:**

- Adapter: [mutaician/inkling2-mini-studies-the-web](https://huggingface.co/mutaician/inkling2-mini-studies-the-web)
- Training set: [mutaician/inkling2-mini-study-notes-2026](https://huggingface.co/datasets/mutaician/inkling2-mini-study-notes-2026)
- Exam: [mutaician/inkling2-mini-offline-exam-2026](https://huggingface.co/datasets/mutaician/inkling2-mini-offline-exam-2026)
- Agent trajectories: [mutaician/halo-competition-trajectories](https://huggingface.co/datasets/mutaician/halo-competition-trajectories)

**The exam.** An Examiner model writes questions from the web pages the model read. A question is kept only if a closed-book
model with a 2024 cutoff can't answer it and an independent web source confirms the answer (126 of 280). The
eval marks answers offline: a normalised match with the reference, else the base model (adapter off) judges. That
marking agreed with the Examiner on 95.1% of 630 answers.

## Platforms used

- **Halo** (White Circle): every training run. LoRA SFT for the knowledge adapter, every student and the SFT
  study policies; offline GRPO for the GRPO study policies.
- **Modal**: all GPU work on H200s, using the public Halo image: Halo training, generation with LoRA adapters,
  and every student fine-tune of the learning-to-learn experiment (about $200 of compute in total).
- **Baseten**: the Examiner, DeepSeek-V4.1-Flash, which writes and marks the held-out exams and never writes
  training data; and GLM-5.4, which checks the vetting evidence.
- **Firecrawl**: the model's web reading (search and scrape of current web pages), and the independent sources
  that vet each exam question.
- **Tinker**: sampling from the base
  Inkling-2-Mini, for the model's own study drills, self-tests and replay answers. Never used for training.

## Limits

- Three topics and 126 exam questions: the adapter knows what it studied, not everything that happened after its cutoff.
- Studying a topic is a fine-tune (minutes on one GPU), not a lookup. A real deployment would study in batches.
- Learning to learn: one measured round of improvement on held-out topics (19.3% → 25.9%, one student per
  condition, paired p ≈ 0.06); it did not compound, and its learned style doesn't scale to a larger budget.
- One training seed for the submitted adapter; the eval uses 3 sampling seeds. Retrains vary: an earlier retrain of
  the same config, whose 82 replay rows used benchmark test-split prompts, scored 45.8%.

## Credits

Built on [Halo](https://github.com/whitecircle/halo) (White Circle) and
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines), with ideas from:

- **SEAL** — Zweiger et al., *Self-Adapting Language Models* ([arXiv:2506.10943](https://arxiv.org/abs/2506.10943)):
  a model writes its own training data, rewarded by how the updated model performs.
- **SOAR** — Pourcel, Colas and Oudeyer, *Self-Improving Language Models for Evolutionary Program Synthesis: A Case
  Study on ARC-AGI* ([arXiv:2507.14172](https://arxiv.org/abs/2507.14172)): a model fine-tuned on its own search
  outcomes.
- **Physics of Language Models, Part 3.1** — Allen-Zhu and Li, *Knowledge Storage and Extraction*
  ([arXiv:2309.14316](https://arxiv.org/abs/2309.14316)): rewritten, augmented knowledge is what makes facts
  extractable.
- **EntiGraph** — Yang et al., *Synthetic Continued Pretraining* ([arXiv:2409.07431](https://arxiv.org/abs/2409.07431)):
  learning a small corpus by generating diverse text about it.

Team lead: @mutaician
