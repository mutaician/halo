# Learning to learn: the plan (2026-12-08)

**The claim we are after:** Inkling-2-Mini gets better at *teaching itself*. Over rounds, the study material it writes
for a new topic teaches a fresh copy of itself more, at the same token budget, with no outside guide. The study
skill lives in the weights (a Halo LoRA). Everything that trains runs on Halo.

Everything before this (M0 to H4, the 8-strategy menu, the per-note probe) is a **baseline or a failed attempt**
and is reported as such:
- **Fixed recipe baselines:** our menu + practice questions (M0d, vetted 35.5%) and multi-angle re-study (H4, 62%).
- **Failed attempts:**
  - Picking strategies from a menu did not beat using all 8 equally.
  - Ranking single notes was noise.
  - Reasoning-format training rows (variant c) made results worse.

  The lessons: a fixed menu is too coarse a lever, and single-note rewards are too noisy.

## What we take from each paper
| Paper | What we take |
|---|---|
| **SEAL** (2506.10943) | The model writes its own fine-tuning data. The reward is accuracy *after a real fine-tune* on it, not a proxy. The outer loop is ReST-EM: sample K candidates, keep the winners, SFT the policy on them, repeat. |
| **SOAR** (2601.18778) | Teacher and student are copies of one model; the student restarts from base every round. A **grounded reward** = student accuracy after training − before, on questions the teacher never sees. Grounded beat intrinsic rewards (no collapse). Average over runs for noise. Structure and well-posedness matter more than correctness. |
| **Physics of LMs 3.1** (knowledge augmentation) | Facts stored once are not retrievable; varied restatements make them so. H4 confirms this on Inkling (+27 points). The policy should *discover* this, and the equal-token budget forces it to do so efficiently. |
| **EntiGraph** (2409.07431) | Diversity from relations between entities, *across* pages. The policy writes per topic with all pages in view, so it can link entities. |
| **Active Reading** (2508.09494) | The model writes its own study plan for a document, then follows it. Our policy output = a plan plus material, both free-form. |

Our own addition, to make SEAL-style real-fine-tune rewards affordable on a 26B model: **one fine-tune scores many
candidates.** Facts from different topics barely interfere, so one LoRA trained on {topic A: candidate 1, topic B:
candidate 2, ...} gives a reward for every topic in it. Rotating candidates over K runs scores all K×T pairs with K
fine-tunes (a Latin square).

## The loop
```
 round k policy (base + study LoRA_k)
   │ for each training topic: read its pages, write a study plan + material (free-form, ≤ B tokens)   × K samples
   ▼
 student = fresh base Inkling + new LoRA, trained (Halo) on one candidate per topic   × K runs (Latin square)
   │ takes the topic's self-quiz, closed book; grades itself
   ▼
 reward(topic, candidate) = quiz accuracy after − before (SOAR)
   │ keep the best candidate per topic (ReST-EM; SEAL)
   ▼
 Halo SFT: pages → winning material  ⇒  study LoRA_{k+1}
```
- **Self-quiz (the reward, no outside guide):**
  - Before any study, the **frozen base model** writes about 40 questions per topic from its pages.
  - It drops the ones it already answers closed-book (novelty, done by the model itself).
  - The questions are never trained on. The learner grades its own answers, which H4 showed works.
  - The policy being trained never writes these questions, so it can't make them easier.
- **The Examiner** (vetted, independent sources) only judges the final measurement and never touches training.
- **Equal tokens:** every candidate is capped at the same budget B per topic, so the policy must improve *quality*, not volume.

## Milestones (exit checks)
- **L0, topic pool.**
  - Automatic gap-finding (step 1): recent news searched with Firecrawl; the model quizzes itself on headlines; misses become topics.
  - About 18 topics: 12 for training the policy, 6 held out.
  - Per topic: pages, the self-quiz, and an Examiner exam vetted as before.
  - *Exit:* 18 topics where the base model is ≤ 20% on both quiz and exam.
- **L1, is there a reward signal? (gate, before any policy training).**
  - Round 0 (the base policy) writes K = 4 candidates per training topic: 4 Latin-square fine-tunes.
  - Plus one repeat run with a different seed, to measure noise.
  - *Exit:* candidate rewards differ by more than the seed-to-seed noise.
  - If not, raise the signal (more quiz questions, larger B, r = 2 averaging, as SOAR does) before going on. This is the gate the menu and probe attempts failed.
- **L2, rounds 1–2 of the outer loop.**
  - Halo SFT of the study LoRA on the winners, then new candidates from it.
  - Rewards must rise round over round on the training topics.
- **L3, the result (M2).**
  - On the 6 held-out topics, at equal tokens, a fresh student is trained on material from:
    - the base policy (round 0);
    - round 1;
    - round 2;
    - our fixed menu, the best hand-designed baseline;
    - H4-style multi-angle;
    - random-candidate selection, a control for "sample more" versus "learn to pick";
    - raw pages.
  - Scored by the Examiner on vetted exams, with old knowledge and the general check.
  - *Exit:* the curve over rounds, and whether the learned policy matches or beats the hand-designed recipes.
- **L4, what it learned.**
  - Classify the round-0 vs round-2 material: format, number of angles per fact, entity links, planning.
  - This is the "what works and can be applied" section: the recipe the model found for itself.
- **Submission** after L3/L4: the study LoRA and datasets on Hugging Face, one eval command, and the writeup.

## Budget and compute
- **Spending limits:** Modal has about $45 left; Tinker is used only for free sampling with the *base* model (round 0 candidates, quizzes, grading).
- **Generating with the study LoRA is slow.** Halo's docs (models/inkling2.md, Inkling-2-Mini): "no engine run has served Mini's adapters", so generation with the study LoRA runs in transformers on the H200 (about 65 tokens/s at batch 16). Keep it small: effort 0.2, a reasoning cap, and B ≈ 2–3K tokens per topic.
- **Per round:**
  - K = 4 student fine-tunes (about 10 min each with quiz) ≈ $3;
  - policy SFT ≈ $1;
  - generation with the LoRA (12 topics × 4 × B) ≈ $3.
- **Total:** L1 + 2 rounds + L3 ≈ $30–35. Tight. If L1 shows no signal, stop and rethink before spending the rest.
