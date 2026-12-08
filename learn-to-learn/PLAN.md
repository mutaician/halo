# Halo plan: a model that goes online, learns, and keeps it (v4, 2026-12-07)

**The idea:** small models often run sealed off from the internet. Today they get new information through RAG or search tools, which disappear when the connection does.

We post-train **Inkling-2-Mini** (Thinking Machines; 26.4B total, 3.4B active, about 5.4B effective per token because its middle layers run three times; Apache-2.0), with Halo, to **find what it doesn't know, look it up on the web itself, study it, and write it into its own weights**. Afterwards, with no internet and nothing to retrieve, it still knows and can *use* what it learnt.

The target is **improvement, not memorisation:** answering questions phrased in new ways, combining new facts with old knowledge, and reasoning with them, without forgetting what it knew before. The "learning to learn" step: the model is trained to get better at *how it studies*.

## The loop (the demo centrepiece)
```
            ┌───────────────────────────────────────────────────────────┐
            │                                                           │
  1 EXPLORE ──► 2 STUDY ──► 3 LEARN ──► 4 TEST (offline) ──► 5 LEARN TO LEARN
  find gaps,   write own    fine-tune    closed-book,        reward the study
  search and   study notes  the weights  no internet:        notes that made the
  read the web from pages   (Halo LoRA)  new wording,        answers possible,
  (Firecrawl)                            combining facts,    train on them; failed
                                         no forgetting       topics go back to 1
```
1. **Explore.** The model quizzes itself on candidate topics: it answers, then checks against a quick search. Wrong or unsure answers mark a **knowledge gap** (the Into-the-Unknown idea). It then searches and reads pages on those gaps with Firecrawl. White Circle can score these runs ("reads its sources", "doesn't invent URLs").
2. **Study.** From each page the model writes its own study material. Following Active Reading, it first chooses *how* to study each page: paraphrases, question-answer pairs, implications, links to what it already knows, worked uses of the information. Following EntiGraph, it connects entities across pages for diversity.
3. **Learn.** Halo fine-tunes the weights on that material (LoRA, SFT), mixed with a small replay of general data so it doesn't forget.
4. **Test, offline.** No internet, no retrieval. The questions are written by the **examiner** (a separate large model on Baseten) from the pages and never shown to the model during study. They cover:
   - **Recall in new wording.**
   - **Combining** a new fact with an old one (two-hop).
   - **Using** the information to reason.
   - **Forgetting:** the model's old benchmarks must not drop.
5. **Learn to learn.** Notes are rewarded when they make held-out questions answerable, and the model is trained to write notes like that (SEAL's idea).
   - SEAL does a fine-tune inside every RL step, which is too expensive here.
   - **Our cheap proxy:** score each note by whether a frozen copy of the model, given only that note, answers the held-out questions. Then train on the best notes (rejection sampling, ReST-style) or with GRPO in Halo.
   - Topics that still fail go back to step 1, so memory decides what to study next (our Memory-R+ lesson: memory selects data, it isn't the reward).

## Roles
- **Learner:** the model being improved. It owns every learning decision: which topics, what to search, what to read, how to study.
- **Examiner:** a separate large model (DeepSeek-V4.1-Flash on Baseten). It only **measures**:
  - writes the validation, test and old-knowledge question sets from the pages;
  - marks answers worded differently from the reference;
  - for now, checks the learner's self-quiz for gaps.
  It never writes anything the learner trains on, which would be distillation, not self-improvement.

## Related work: what exists, and what's new here
| Work | What it does | Missing compared with ours |
|---|---|---|
| **ALAS** (2508.15805), the closest | An agent builds a curriculum for a domain, searches the web, turns results into Q&A and fine-tunes the model with SFT + DPO | A fixed pipeline driven by a large LLM. The model doesn't find its own gaps or learn to study better |
| **SEAL**, Self-Adapting LMs (2506.10943, NeurIPS 2025) | The model writes its own fine-tuning data ("self-edits"), trained with RL using post-update accuracy as the reward | Given passages, no web, no gap-finding. The inner fine-tune per RL step is costly |
| **Active Reading** (2508.09494, ICLR 2026) | The model picks per-document study strategies and generates training data. Big gains over plain fine-tuning; keeps scaling where paraphrase and QA saturate | No web, no gap-finding, no learning of the study policy itself |
| **EntiGraph**, synthetic continued pretraining (2409.07431, ICLR 2025) | Entity-graph synthetic data from a small corpus; recovers 80% of the open-book gain | Fixed pipeline; documents are given |
| **Into the Unknown**, self-learning LLMs (2402.09147) | Finds gaps from the model's own hallucinations ("Points in the Unknown", curiosity score), then learns them | Little on how it studies; no learning-to-study |
| **Self-Tuning** (2406.06326) | Feynman-style self-teaching on new documents | Documents are given |
| Agentic-TTT (2610.12002), prequential test-time learning (2609.35911) | Learned policies for when and how to update weights at test time | Different setting (task streams); IDs taken from search snippets, not yet read |
| Forgetting in self-evolving agents (2605.09315), "Are self-evolving agents continual learners?" (2610.25858) | Measure capability loss over adaptation | These are our forgetting check; read before H3 |

**What's new:**
- One small model runs the whole loop itself: finds its gaps, explores the live web, studies, and learns to study better.
- Tested offline, for improvement rather than recall.
- On a tight, fully reported budget.
- Built on Halo, reproducible with one command on Modal.

**Motivation:** a16z, *"OpenAI's Cofounder & Research Chief Explain Self-Improving AI"* (https://youtu.be/h_aA1-R70E8).

**Known failures to design around:**
- Paraphrasing saturates (EntiGraph, Active Reading), so we use diverse strategies.
- Fine-tuned facts often fail to carry into multi-hop reasoning or the reverse direction ("ripple" effects, the reversal curse), so we test combining and reverse questions explicitly.
- Forgetting, so we use replay and an old-benchmark check.

## Model and track
- **Inkling-2-Mini**, entered on **Best Inkling post-training**: 82 teams, against 25–26 on Nemotron and Muse. It's the user's choice: Thinking Machines' model, Tinker credit, and a looped model fits a learning-to-learn story.
- **In Halo:** `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`, LoRA on one card. Weights load as 52.8 GB bf16; peak 81.5 GiB at 7.3k-token rows. Needs an **H200** ($4.99/h on Modal); an H100 80 GB is too small.
- **Watch for:** the model card warns of long reasoning loops, so every call caps output tokens and turns. It is "not the strongest small model for multi-turn chat or for instructions with many constraints", so prompts stay simple.

## Compute and credits (spread across the work, not spent in one go)
| Source | Use | Plan |
|---|---|---|
| **Laptop** (RTX 5060 8 GB, 30 GB RAM, 32 cores, Ollama installed, 82 GB disk free) | Smoke test S with Qwen3-1.7B (inference and LoRA); later S2, the Inkling-2-Mini GGUF (~20 GB) through Ollama or llama.cpp with experts offloaded to CPU RAM | Free |
| **Tinker** ($6.86 balance) | **Free tier for Inkling-2-Mini** (`thinkingmachines/Inkling-2-Mini:peft:65536:free`: free sampling and LoRA training, 64K context, rate-limited, needs a positive balance, which we have). Used for bulk Inkling sampling and **hosting the final adapter** behind its OpenAI-compatible endpoint for the demo | Free; paid rates if needed ($0.50/M sample, $0.75/M train) |
| **Modal** ($130, less is better) | **The official training runs, in Halo**, on one H200; final evaluation | ≈ $50–90 |
| **Firecrawl** (51,500 credits) | Step 1, search and read; every page cached so runs replay without the web | ≈ 5–15k credits |
| **Baseten Model APIs** ($100) | **Examiner:** writes the held-out test questions; answer-equivalence checker | ≈ $20–40 |
| White Circle | Scoring exploration trajectories | Amount to check |
| Hugging Face | Datasets, LoRA adapters, results Space | Free |

**Rule:** the competition requires Halo, so every reported training run is done in Halo on Modal. Tinker is for sampling, smoke tests and hosting. Tinker training, if used at all, is labelled as such and not reported as the result.

**Tracks:** Best Inkling post-training (main); Best use of Modal, Firecrawl, Baseten and White Circle.

## Milestones (exit checks)
- **S, local smoke test of the loop with Qwen3-1.7B (≈ free).** The loop is checked on a small model that fits the laptop GPU *before* Inkling is involved. One topic, all five steps, tiny scale.
  - **Explore:** Qwen3-1.7B (vLLM or HF on the RTX 5060) quizzes itself on one 2026 topic and logs its gaps.
  - **Search:** Firecrawl finds and reads about 5 pages (≈ 20 credits).
  - **Study:** Qwen3-1.7B writes study notes.
  - **Test questions:** Baseten writes 10 held-out questions (≈ $0.05).
  - **Learn:** LoRA on the laptop GPU (PEFT/TRL; Halo's images target datacenter GPUs, so Halo comes in at M0).
  - **Test, offline:** before and after, against "fine-tune on raw pages", plus an upper bound with the notes in context.
  - **Learn to learn:** one round of note scoring.
  - *What it catches:* answer parsing, token caps, Firecrawl page quality, question leakage, LoRA data shape, time per step.
  - *Exit:* every step runs end to end with logs and the issues are fixed. Only then does Inkling come in (S2).
- **S2, Inkling-2-Mini locally, later.** Once S passes: the same loop's inference steps with the Inkling GGUF through Ollama or llama.cpp on the laptop, to catch model-specific issues (chat template, reasoning loops) before the Modal runs.
- **M0, proof on one topic (Halo on Modal, one H200).**
  - Pick one 2026 topic the base model gets wrong. Run explore, then study on about 10 pages, LoRA in Halo on Modal, then test offline (≈ $5).
  - *Exit:* closed-book accuracy on held-out questions goes up against base, and against "fine-tune on the raw pages", with no drop on the old-knowledge check. If not, we learn why, before spending anything.
- **M1, loop at small scale.**
  - About 20 topics found automatically by the gap search. All five steps run end to end, Halo for the fine-tune, the cheap step-5 proxy.
  - *Exit:* a table of base, raw pages, the model's own notes and the notes chosen by learning-to-learn, at equal tokens, on all four test kinds.
- **M2, learning to learn.**
  - Two to three rounds of step 5.
  - *Exit:* do notes from the round-k model teach better than round-0 notes on *new* topics? This is the RSI result.
- **M3, scale on Modal.**
  - The best setting on about 100 topics. Final adapters and evaluation. Equal-compute controls throughout.
  - *Exit:* final results table and curves per round.
- **M4, submit by Dec 12.**
  - Recorded demo of the loop: topic, gap, web, notes, offline answers.
  - `halo/` code with a one-command Modal rerun (cached web pages so it's replayable).
  - Hub artefacts, write-up, track entries.

**If time runs short:** M0 + M1 make a complete entry. M2 is the headline if it works. M3 adds scale.

## Risks
- **Local speed:** with experts on CPU RAM, local generation may be slow. Smoke tests stay tiny, and bulk sampling moves to the Tinker free tier (rate-limited) or vLLM on Modal.
- **Tinker hosting of a Halo adapter:** uploads must match Tinker's LoRA tensor names and shapes for Inkling-2-Mini. If they don't, the final adapter is served with vLLM on Modal or trained the same way on Tinker for hosting only.
- **Small models learn facts poorly from little text:** hence diverse study strategies, several epochs, and the raw-pages control to show the difference.
- **Grading:** answers must be short and checkable (names, dates, numbers), with the Baseten checker for differently worded answers.
- **Halo's role:** its LoRA SFT and GRPO are well documented. The loop logic is our own Python around it.

## Needed from the user
1. Keys in a git-ignored `halo/.env` (`FIRECRAWL_API_KEY`, `BASETEN_API_KEY`, `TINKER_API_KEY`), and the first two as Modal secrets (`firecrawl-secret`, `baseten-secret`), created by you so they never pass through chat.
2. The White Circle credit amount, once redeemed.
3. Raise the Modal workspace budget when M3 starts.
