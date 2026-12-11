"""Learning to learn (L2L.md): the learner writes its own training examples, free-form; real Halo fine-tunes say
which examples taught it; it is trained to write examples like those.

L1 (gate): is there a reward signal?
  .venv/bin/python -m loop.l2l candidates --round 0      # K samples per page from the base policy (Tinker, free)
  .venv/bin/python -m loop.l2l jobs --round 0            # Latin square: K student runs + 1 seed repeat
  modal run --detach modal_m0.py::students_main --jobs runs/l2l/jobs-r0.json
  .venv/bin/python -m loop.l2l rewards --round 0         # self-graded quiz accuracy per (topic, candidate) + noise
L2 (rounds): policy trained on the winners, then new candidates from it
  .venv/bin/python -m loop.l2l winners --round 0          # -> policy-rows-r1.json, gen-prompts.json
  modal run --detach modal_m0.py::policy_main --rows runs/l2l/policy-rows-r1.json --name r1 \
      --gen-prompts runs/l2l/gen-prompts.json --gen-name r1
  modal volume get l2l-halo /l2l/gen/r1.json runs/l2l/remote/gen/r1.json
  .venv/bin/python -m loop.l2l candidates --round 1 && ... jobs / students / rewards as in L1
"""
import argparse
import json
import random
import re
import statistics as st

from loop.common import Run
from loop.l2l_topics import ANSWER_SYS, selfgrade
from loop.tinker_gen import Tinker

RUN = Run("l2l")
K = 4                 # candidates per topic per round
N_TRAIN = 12          # topics the policy learns from; the rest of the pool is held out for L3
BUDGET_CHARS = 2400   # per page, all PROMPT + RESPONSE text: equal for every candidate and every policy
REPLAY_SHARE = 0.2
# Student quiz from round 1 on (cost: the quiz was 75-90% of L1's H200 time): a fixed 30 questions per topic and a
# 64-token reasoning cap. Rewards only rank candidates within a round; the claim is measured in L3.
QUIZ_N = {0: None}
QUIZ_N_DEFAULT = 30
THINK = {0: 300}
THINK_DEFAULT = 64

STUDY = """You will be tested later on what this page says, closed book: you will not see the page again, and you
will not see the questions in advance. Now you can train yourself on examples that you write. Each example is a
PROMPT and the RESPONSE you want to learn to give to it. Decide for yourself how best to study this page, then write
the examples. Start with one line, PLAN: <how you will study it>. Use at most about {words} words in total.
Write each example exactly as:
PROMPT: <text>
RESPONSE: <text>

PAGE:
{page}"""


def study_prompt(page: str) -> str:
    return STUDY.format(words=BUDGET_CHARS // 6, page=page)


def parse_examples(text: str) -> tuple[str, list[dict]]:
    """Plan line + PROMPT/RESPONSE examples, cut to the character budget (the equal-token rule)."""
    plan = (re.search(r"PLAN:\s*(.+)", text) or [None, ""])[1].strip()
    rows, used = [], 0
    for m in re.finditer(r"PROMPT:\s*(.+?)\s*RESPONSE:\s*(.+?)(?=\n\s*PROMPT:|\Z)", text, flags=re.S):
        p, r = m.group(1).strip(), m.group(2).strip()
        if not p or not r:
            continue
        if used + len(p) + len(r) > BUDGET_CHARS:
            break
        used += len(p) + len(r)
        rows.append({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": r}]})
    return plan, rows


def used(text: str) -> int:
    return sum(len(m["content"]) for r in parse_examples(text)[1] for m in r["messages"])


def split():
    pool = RUN.load("pool.json")
    return pool[:N_TRAIN], pool[N_TRAIN:]


def candidates(rnd: int):
    train, _ = split()
    if rnd != 0:
        return candidates_from_policy(rnd)
    T = Tinker(RUN)
    cands = {}
    for t in train:
        prompts = [study_prompt(p["markdown"]) for p in t["pages"]]
        per_k = [T.think(prompts, max_new=1100, think=400, temperature=1.0, salt=f"|r{rnd}k{k}") for k in range(K)]
        # equal size: a sample using < 80% of the budget is drawn again (up to 3 times), the fullest one kept, so
        # rewards compare what was written, not how much
        for k in range(K):
            for retry in range(1, 4):
                short = [i for i, x in enumerate(per_k[k]) if used(x) < 0.8 * BUDGET_CHARS]
                if not short:
                    break
                again = T.think([prompts[i] for i in short], max_new=1100, think=400, temperature=1.0,
                                salt=f"|r{rnd}k{k}retry{retry}")
                for i, x in zip(short, again):
                    if used(x) > used(per_k[k][i]):
                        per_k[k][i] = x
        cands[t["topic"]] = []
        for k in range(K):
            parsed = [parse_examples(x) for x in per_k[k]]
            cands[t["topic"]].append({"k": k, "plans": [p for p, _ in parsed], "raw": per_k[k],
                                      "rows": [r for _, rs in parsed for r in rs]})
        RUN.log("candidates", round=rnd, topic=t["topic"],
                rows=[len(c["rows"]) for c in cands[t["topic"]]],
                chars=[sum(len(m["content"]) for r in c["rows"] for m in r["messages"]) for c in cands[t["topic"]]])
    RUN.save(f"cands-r{rnd}.json", cands)


def gen_prompts() -> tuple[list[str], list[tuple[str, int]]]:
    train, _ = split()
    keys = [(t["topic"], i) for t in train for i in range(len(t["pages"]))]
    return [study_prompt(p["markdown"]) for t in train for p in t["pages"]], keys


def candidates_from_policy(rnd: int):
    """Round k >= 1: the k samples the study LoRA wrote on the H200 (modal_m0.py policy_gen), downloaded."""
    gen = [json.loads((RUN.dir / "remote" / "gen" / f"r{rnd}-k{j}.json").read_text())[0] for j in range(K)]
    _, keys = gen_prompts()
    cands = {}
    for k, outs in enumerate(gen):
        by_topic = {}
        for (topic, i), x in zip(keys, outs):
            by_topic.setdefault(topic, []).append(x)
        for topic, raw in by_topic.items():
            parsed = [parse_examples(x) for x in raw]
            cands.setdefault(topic, []).append({"k": k, "plans": [p for p, _ in parsed], "raw": raw,
                                                "rows": [r for _, rs in parsed for r in rs]})
    for topic, cs in cands.items():
        RUN.log("candidates", round=rnd, topic=topic, rows=[len(c["rows"]) for c in cs],
                chars=[sum(len(m["content"]) for r in c["rows"] for m in r["messages"]) for c in cs])
    RUN.save(f"cands-r{rnd}.json", cands)


def winners(rnd: int):
    """ReST-EM / SEAL: keep, per topic, the candidate that taught the student most, if it beat the topic's mean.
    The policy for round rnd+1 trains on the winners of rounds 0..rnd: page prompt -> what was written for it."""
    train, _ = split()
    rows, kept = [], {}
    for r in range(rnd + 1):
        R = RUN.load(f"rewards-r{r}.json")["reward"]
        cands = RUN.load(f"cands-r{r}.json")
        for t in train:
            rew = {int(k): v for k, v in R[t["topic"]].items()}
            best = max(rew, key=rew.get)
            others = [v for k, v in rew.items() if k != best]
            if rew[best] <= st.mean(others):
                continue
            kept[f"r{r}:{t['topic']}"] = {"k": best, "reward": rew[best], "others_mean": round(st.mean(others), 3)}
            for p, raw in zip(t["pages"], cands[t["topic"]][best]["raw"]):
                rows.append({"messages": [{"role": "user", "content": study_prompt(p["markdown"])},
                                          {"role": "assistant", "content": raw}]})
    RUN.save(f"policy-rows-r{rnd + 1}.json", rows)
    RUN.save(f"winners-r{rnd}.json", kept)
    prompts, _ = gen_prompts()
    RUN.save("gen-prompts.json", prompts)
    RUN.log("winners", round=rnd, topics=len(kept), rows=len(rows))


def grpo_data(last_round: int = 2):
    """Offline GRPO groups (Halo's format): one row per (round, topic, page): the page prompt, the K candidates'
    study sets for that page, and each candidate's measured topic reward. Advantages are normalised per group by
    Halo, so rounds measured with different quiz settings mix safely."""
    train, _ = split()
    groups = []
    for r in range(last_round + 1):
        R = RUN.load(f"rewards-r{r}.json")["reward"]
        cands = RUN.load(f"cands-r{r}.json")
        for t in train:
            rew = {int(k): v for k, v in R[t["topic"]].items()}
            cs = cands[t["topic"]]
            for i, p in enumerate(t["pages"]):
                comps = [c["raw"][i] for c in cs]
                if len(set(rew.values())) < 2 or any(not x.strip() for x in comps):
                    continue
                groups.append({"prompt": [{"role": "user", "content": study_prompt(p["markdown"])}],
                               "completions": [[{"role": "assistant", "content": x}] for x in comps],
                               "rewards": [float(rew[c["k"]]) for c in cs]})
    RUN.save("grpo-rows.json", groups)
    RUN.log("grpo_data", groups=len(groups), completions=sum(len(g["completions"]) for g in groups))


def with_replay(rows: list, seed: int) -> list:
    replay = Run("m0").load("inputs.json")["replay_rows"]
    size = lambda r: sum(len(m["content"]) for m in r["messages"])
    budget = sum(map(size, rows)) * REPLAY_SHARE / (1 - REPLAY_SHARE)
    rng = random.Random(seed)
    pool = [{"messages": [{"role": "user", "content": x["q"]}, {"role": "assistant", "content": x["a"]}]} for x in replay]
    rng.shuffle(pool)
    out, used = list(rows), 0
    for r in pool:
        if used >= budget:
            break
        out.append(r)
        used += size(r)
    rng.shuffle(out)
    return out


def jobs(rnd: int):
    """Latin square: in run j, topic i trains on its candidate (i + j) mod K, so K runs score every candidate.
    Run 'j0s1' repeats run 0 with another training seed: the noise floor."""
    train, _ = split()
    cands = RUN.load(f"cands-r{rnd}.json")
    n = QUIZ_N.get(rnd, QUIZ_N_DEFAULT)
    quiz = {t["topic"]: [{"q": q["q"], "a": q["a"]} for q in t["quiz"][:n]] for t in train}
    out, assign = [], {}
    for j, seed in [(j, 0) for j in range(K)] + [(0, 1)]:
        name = f"r{rnd}-j{j}" + (f"s{seed}" if seed else "")
        pick = {t["topic"]: (i + j) % K for i, t in enumerate(train)}
        rows = [r for t in train for r in cands[t["topic"]][pick[t["topic"]]]["rows"]]
        out.append({"name": name, "rows": with_replay(rows, seed), "quiz": quiz, "system": ANSWER_SYS, "seed": seed,
                    "think": THINK.get(rnd, THINK_DEFAULT)})
        assign[name] = pick
    RUN.save(f"jobs-r{rnd}.json", out)
    RUN.save(f"assign-r{rnd}.json", assign)
    RUN.log("jobs", round=rnd, runs=len(out), rows=[len(j["rows"]) for j in out])


def rewards(rnd: int):
    train, _ = split()
    assign = RUN.load(f"assign-r{rnd}.json")
    n = QUIZ_N.get(rnd, QUIZ_N_DEFAULT)
    quiz = {t["topic"]: t["quiz"][:n] for t in train}
    T = Tinker(RUN)
    acc = {}
    for name in assign:
        ans = json.loads((RUN.dir / "remote" / "students" / name / "answers.json").read_text())
        acc[name] = {}
        for t, qs in quiz.items():
            ok = selfgrade(T, qs, ans[t])
            acc[name][t] = round(sum(ok) / len(ok), 3)
    reward = {t: {} for t in quiz}
    for name, pick in assign.items():
        if name.endswith("s1"):
            continue
        for t, k in pick.items():
            reward[t][k] = acc[name][t]
    base = f"r{rnd}-j0"
    noise = [abs(acc[base][t] - acc[base + "s1"][t]) for t in quiz]
    spread = [max(v.values()) - min(v.values()) for v in reward.values()]
    summary = {"mean_reward": round(st.mean(v for r in reward.values() for v in r.values()), 3),
               "seed_noise_mean_abs": round(st.mean(noise), 3), "candidate_spread_mean": round(st.mean(spread), 3),
               "per_run_mean": {n: round(st.mean(a.values()), 3) for n, a in acc.items()}}
    RUN.save(f"rewards-r{rnd}.json", {"acc": acc, "reward": reward, "summary": summary})
    RUN.log("rewards", round=rnd, **summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["candidates", "jobs", "rewards", "winners", "grpo_data"])
    ap.add_argument("--round", type=int, default=0)
    a = ap.parse_args()
    {"candidates": candidates, "jobs": jobs, "rewards": rewards, "winners": winners,
     "grpo_data": grpo_data}[a.step](a.round)
