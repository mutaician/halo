# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, baseten, firecrawl
- Team lead: @mutaician
- Branch of the public fork that holds the final code: work

## What changed and why

Inkling-2-Mini is frozen at its cutoff, and retrieval only patches that while a network is there. We post-train it
with Halo to *study*: the model reads current web pages, writes its own question-answer drills, tests itself and
re-studies what it missed, and Halo LoRA SFT writes the result into its weights, mixed with replay of its own
general answers so old abilities stay. Offline, with no retrieval, it then knows the new facts and can use them,
including backwards. Beyond this fixed study recipe, a learning-to-learn experiment (`learn-to-learn/L2L.md`)
trains the study policy itself on its own outcomes, with fresh Halo students per candidate and SFT and offline
GRPO policies, as a first measured step toward a model that improves how it learns.

## Result

Accuracy on 126 vetted questions about three 2026 topics (the World Cup, the Nobel Prize in Medicine, a claimed
Riemann proof), answered offline with no retrieval: **15.9% for the base model, 59.8% with the adapter** (%, mean of
eval seeds 0, 1, 2; sd 0.8 and 0.5). One H200, Halo 1.3.0 image, temperature 0.6, reasoning capped at 300 tokens;
answers marked offline by the base model against references (95.1% agreement with an external Examiner on 630
answers). Adapter training seed 0.

- new facts, recall (71): 14.1 to 59.2
- new facts, reverse (27): 6.2 to 60.5
- new facts, use (28): 29.8 to 60.7
- old general knowledge (41): 99.2 to 97.6

## How to reproduce

```bash
python learn-to-learn/eval/eval.py --adapter mutaician/inkling2-mini-studies-the-web
```

One H200, about 35 minutes for 3 seeds (the base model, `python learn-to-learn/eval/eval.py`, about 45). Training:
`CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py
learn-to-learn/configs/inkling2-mini-studies-the-web.yaml`, about 13 minutes on one H200.

## What it builds on

Halo (White Circle); Inkling-2-Mini (Thinking Machines); ideas from SEAL (https://arxiv.org/abs/2506.10943), SOAR
(https://arxiv.org/abs/2507.14172), Physics of Language Models Part 3.1 (https://arxiv.org/abs/2309.14316) and
EntiGraph (https://arxiv.org/abs/2409.07431); replay prompts from the train splits of UltraChat 200k and GSM8K.

## Limits

Three topics and 126 exam questions: the adapter knows what it studied, not everything that happened after its cutoff. Studying is a
fine-tune, not a lookup. One training seed; retrains vary (an earlier retrain of the same config, whose replay used
test-split prompts, scored 45.8%). The eval's own marking is slightly lenient on wrong answers. Learning to learn
gave one round of measured gain on held-out topics that did not compound, and the learned style does not scale to
a 2x budget (25.4% against the recipe's 39.6%).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
