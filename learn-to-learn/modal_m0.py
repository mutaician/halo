"""M0: the learn-from-the-web loop on Inkling-2-Mini, trained with Halo on one Modal H200.

The same three topics, pages and Examiner exams as the Qwen runs (runs/qa-*), so the numbers compare directly.
Stages, each saved to the Modal volume `l2l-halo` under /m0[-smoke]/ so a crash resumes where it stopped:
  1. base exam: closed-book answers to every test and old-knowledge question
  2. the learner writes its own study material from each page: notes in the 8 menu strategies, then practice
     questions from each note (Inkling reasons first: effort 0.2 with budget forcing), plus replay answers
  3. Halo LoRA SFT (examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml, retuned for a small dataset)
  4. trained exam: the same questions with the adapter, plus recall of its own practice questions

Answers are marked afterwards on the laptop by the Examiner (loop/m0_score.py), from the files on the volume.

  .venv/bin/python -m loop.m0_inputs                 # once: pack pages, exams and prompts into runs/m0/inputs.json
  modal run --detach modal_m0.py::main --smoke       # plumbing check, a few calls per stage and 2 training steps
  modal run --detach modal_m0.py::main [--variant d] # full M0 (variants: see VARIANTS)
  modal run --detach modal_m0.py::selftest_main      # H4 self-test of the round-1 adapter (loop/h4.py)
"""
import json
from pathlib import Path

import modal

MODEL = "thinkingmachines/Inkling-2-Mini"
VOL = Path("/mnt/halo")
EFFORT = 0.2
END = ("<|end_message|>", "<|content_model_end_sampling|>")

app = modal.App("l2l-m0")
# Training variants over the same study material: "" is Halo's recipe as shipped (r16, 4 epochs, lr 3e-4) and
# underfits (recall of its own practice answers 20-34%); "b" trains harder.
VARIANTS = {"": {}, "b": {"num_train_epochs": 10.0, "learning_rate": 5e-4, "lora_r": 64, "lora_alpha": 128}}
# "c" = "b" with training rows in the exam's own format: the answer system prompt, a short reasoning turn
# (the template's reasoning_content), then the answer. Exams for "c" (base model included) are rendered by the same
# chat template, so what the model is tested on is what it was trained on.
VARIANTS["c"] = dict(VARIANTS["b"], log_decoded_samples=True)
MATCHED = {"c"}
# "d" = "b" with replay v2 (loop/replay_gen.py): 120 distinct prompts with the base model's own answers, at most 20%
# of the training rows' characters and never repeated. Up to "c", replay was 32 prompts repeated ~10x per epoch,
# 64% of the assistant tokens.
VARIANTS["d"] = dict(VARIANTS["b"])
# H4 (loop/h4.py): "d"'s data plus re-study rows. "h4": the learner's new practice questions for the facts it missed
# in its own paraphrase self-test; "h4ctl": the same number of facts chosen at random (inputs["extra_rows"]).
VARIANTS["h4"] = dict(VARIANTS["d"])
VARIANTS["h4ctl"] = dict(VARIANTS["d"])
REPLAY_V2 = {"d", "h4", "h4ctl"}
EXTRA = {"h4", "h4ctl"}
# L2L: the study policy (writes study examples for a page) is a light adapter: few rows, and it must learn a way of
# studying, not memorise pages.
VARIANTS["policy"] = {"num_train_epochs": 3.0, "learning_rate": 2e-4, "lora_r": 16, "lora_alpha": 32}
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo",
          "HALO_IN_CONTAINER": "1"})
)
volume = modal.Volume.from_name("l2l-halo", create_if_missing=True, version=2)


# ------------------------------------------------------------------ inference (runs inside the container)
def clean(text: str) -> str:
    for e in END:
        text = text.split(e, 1)[0]
    return text.replace("<|endoftext|>", "").strip()


class Gen:
    """Inkling-2-Mini through transformers (vLLM does not serve Mini's adapters), batched, left-padded."""

    def __init__(self, adapter: str | None = None):
        import torch
        import transformers
        self.torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(MODEL)
        self.tok.pad_token = "<|endoftext|>"
        self.tok.padding_side = "left"
        cls = getattr(transformers, "Inkling2LoopForConditionalGeneration")
        self.model = cls.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.stop = [self.tok.convert_tokens_to_ids(e) for e in END]
        self.pad = self.tok.convert_tokens_to_ids("<|endoftext|>")

    def gen(self, texts: list[str], max_new: int, temperature: float = 0.0, batch: int = 16) -> list[str]:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths share a batch
        out = [""] * len(texts)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=temperature > 0,
                                        temperature=temperature if temperature > 0 else None, top_p=None, top_k=None,
                                        eos_token_id=self.stop, pad_token_id=self.pad)
            for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
                out[i] = self.tok.decode(row, skip_special_tokens=False)
        return out

    def direct(self, prompts: list[str], system: str | None, max_new: int = 48) -> list[str]:
        """Answer straight away (unused for exams: under the template's default effort 0.9 Inkling writes its reasoning
        into the answer anyway, so exams use think() with a short budget)."""
        texts = [self.tok.apply_chat_template(([{"role": "system", "content": system}] if system else [])
                                              + [{"role": "user", "content": p}], tokenize=False)
                 + "<|message_model|><|content_text|>" for p in prompts]
        return [clean(x) for x in self.gen(texts, max_new)]

    def think(self, prompts: list[str], max_new: int, think: int, temperature: float = 0.7,
              system: str | None = None) -> list[str]:
        """Reason for at most `think` tokens at effort 0.2, then the reasoning is closed and it must write the answer."""
        sys_msg = f"<|message_system|><|content_text|>{system}<|end_message|>" if system else ""
        heads = [sys_msg + f"<|message_system|><|content_text|>Thinking effort level: {EFFORT}<|end_message|>"
                 f"<|message_user|><|content_text|>{p}<|end_message|><|message_model|><|content_thinking|>" for p in prompts]
        first = self.gen(heads, think, temperature)
        tails = [h + clean(r) + ("" if any(e in r for e in END) else "\nTime is up; write it now.")
                 + "<|end_message|><|message_model|><|content_text|>" for h, r in zip(heads, first)]
        return [clean(x) for x in self.gen(tails, max_new, temperature)]


def matched_exam(g: "Gen", prompts: list[str], system: str, think: int = 300, max_new: int = 48) -> list[str]:
    """The exam in the training rows' format: the release's chat template (system + user), then reasoning for at most
    `think` tokens, closed if needed, then the answer. Greedy."""
    heads = [g.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": p}],
                                       tokenize=False) + "<|message_model|><|content_thinking|>" for p in prompts]
    first = g.gen(heads, think)
    tails = [h + clean(r) + ("" if any(e in r for e in END) else "\nTime is up; write it now.")
             + "<|end_message|><|message_model|><|content_text|>" for h, r in zip(heads, first)]
    return [clean(x) for x in g.gen(tails, max_new)]


def parse_qa(text: str) -> list[tuple[str, str]]:
    pairs = []
    for line in text.splitlines():
        if "||" in line and "Q:" in line and "A:" in line:
            q, a = line.split("||", 1)
            q, a = q.split("Q:", 1)[-1].strip(), a.split("A:", 1)[-1].strip()
            if 8 < len(q) < 300 and 0 < len(a) < 120:
                pairs.append((q, a))
    return pairs


def halo_extra(variant: str, seed: int = 0) -> dict:
    """Halo SFT settings: examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml, retuned for a small dataset."""
    extra = {
        "pad_token": "<|endoftext|>", "moe_balancing": "none",
        "use_peft": True, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.0,
        "lora_target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        "conversation_field": "messages", "assistant_message_template": "<|message_model|>",
        "packing": True, "max_length": 4096, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 2,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": 3e-4, "lr_scheduler_type": "cosine", "warmup_steps": 3,
        "num_train_epochs": 4.0, "eval_strategy": "no", "logging_steps": 1,
        # step saves also fire on the last step; "no" saves nothing at all
        "save_strategy": "steps", "save_steps": 100000, "save_only_model": True, "save_total_limit": 1,
        "report_to": "none", "dataset_num_proc": 8,
    }
    extra.update(VARIANTS[variant])
    extra["seed"] = seed
    return extra


# ------------------------------------------------------------------ the M0 pipeline
@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=8 * 3600)
def m0(inputs: dict, smoke: bool = False, variant: str = "") -> dict:
    import gc
    import os
    import random
    import time

    out = VOL / ("m0-smoke" if smoke else "m0")
    for d in (VOL / "hf/datasets", VOL / "tmp", out):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(step, **kw):
        line = json.dumps({"t": round(time.time() - t0), "step": step, **kw}, ensure_ascii=False)
        print(line, flush=True)
        with open(out / "log.jsonl", "a") as f:
            f.write(line + "\n")

    def stage(name, fn):
        p = out / f"{name}.json"
        if p.exists():
            return json.loads(p.read_text())
        t = time.time()
        v = fn()
        p.write_text(json.dumps(v, ensure_ascii=False))
        volume.commit()
        log(name, secs=round(time.time() - t))
        return v

    topics = inputs["topics"]
    if smoke:
        topics = {t: {"note_prompts": d["note_prompts"][:2], "test": d["test"][:4], "old": d["old"][:2]}
                  for t, d in list(topics.items())[:1]}
        inputs = dict(inputs, replay_prompts=inputs["replay_prompts"][:2])
    sys_ = inputs["answer_sys"]

    matched = variant in MATCHED

    def exam(g, qs):   # closed book: reason briefly (at most 300 tokens), then a short answer; greedy
        if matched:
            return matched_exam(g, qs, sys_)
        return g.think(qs, max_new=48, think=300, temperature=0.0, system=sys_)

    G = Gen()
    log("loaded", secs=round(time.time() - t0))

    # 1. base exam
    stage("base_answers" + ("-matched" if matched else ""), lambda: {t: {s: exam(G, [q["q"] for q in d[s]]) for s in ("test", "old")}
                                   for t, d in topics.items()})

    # 2. the learner's own study material
    def notes():
        res = {}
        for t, d in topics.items():
            texts = G.think([n["prompt"] for n in d["note_prompts"]], max_new=700, think=600)
            res[t] = [{"page": n["page"], "strategy": n["strategy"], "text": x} for n, x in zip(d["note_prompts"], texts)]
            log("notes", topic=t, n=len(texts), empty=sum(not x for x in texts))
        return res
    N = stage("notes", notes)

    def practice():
        res = {}
        for t, ns in N.items():
            replies = G.think([inputs["qa_prompt"].format(note=n["text"]) for n in ns], max_new=600, think=400)
            res[t] = [{"page": n["page"], "strategy": n["strategy"], "q": q, "a": a}
                      for n, r in zip(ns, replies) for q, a in parse_qa(r)]
            log("practice", topic=t, pairs=len(res[t]))
        return res
    P = stage("practice", practice)
    R = stage("replay", lambda: [{"q": p, "a": a} for p, a in
                                 zip(inputs["replay_prompts"], G.think(inputs["replay_prompts"], max_new=400, think=300, temperature=0.0))
                                 if a])

    del G
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    # 3. Halo LoRA SFT on the learner's practice questions + 20% replay of its own general answers
    sfx = f"-{variant}" if variant else ""
    adapter_dir = out / f"adapter{sfx}"
    if not list(adapter_dir.rglob("adapter_config.json")):
        if matched:
            rows = [{"messages": [{"role": "system", "content": sys_}, {"role": "user", "content": x["q"]},
                                  {"role": "assistant", "content": x["a"],
                                   "reasoning_content": f"From what I studied: {x['a']}."}]}
                    for ps in P.values() for x in ps]
        else:
            rows = [{"messages": [{"role": "user", "content": x["q"]}, {"role": "assistant", "content": x["a"]}]}
                    for ps in P.values() for x in ps]
        if variant in EXTRA:
            add = inputs.get("extra_rows", {}).get(variant)
            if not add:
                raise RuntimeError(f"variant {variant} needs inputs['extra_rows'][{variant!r}] (loop/h4.py restudy)")
            rows += add
        rng = random.Random(0)
        if variant in REPLAY_V2:
            size = lambda r: sum(len(m["content"]) for m in r["messages"])
            budget = sum(size(r) for r in rows) / 4          # replay = 20% of all training characters
            pool = [{"messages": [{"role": "user", "content": x["q"]}, {"role": "assistant", "content": x["a"]}]}
                    for x in inputs["replay_rows"]]
            rng.shuffle(pool)
            used = 0
            for r in pool:
                if used >= budget:
                    break
                rows.append(r)
                used += size(r)
        else:
            replay = [{"messages": [{"role": "user", "content": x["q"]}, {"role": "assistant", "content": x["a"]}]} for x in R]
            rows += [rng.choice(replay) for _ in range(len(rows) // 4)] if replay else []
        rng.shuffle(rows)
        data = out / f"train{sfx}.jsonl"
        data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        log("train_data", rows=len(rows))

        import whitehalo as wh
        os.chdir("/workspace")
        extra = halo_extra(variant)
        if smoke:
            extra["max_steps"] = 2
        t = time.time()
        res = wh.sft(wh.InlineConfig(model_name_or_path=MODEL, output_dir=adapter_dir, dataset=(str(data),),
                                     extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extra.items())))
        volume.commit()
        log("train", returncode=res.returncode, secs=round(time.time() - t))
        if res.returncode != 0:
            raise RuntimeError(f"halo sft exited {res.returncode}")
    found = sorted(adapter_dir.rglob("adapter_config.json"))
    if not found:
        raise RuntimeError(f"no adapter saved under {adapter_dir}: {[str(p) for p in adapter_dir.rglob('*')][:30]}")
    adapter = str(found[-1].parent)
    log("adapter", path=adapter)

    # 4. trained exam (+ recall of its own practice questions: did the training take at all?)
    G = Gen(adapter=adapter)
    stage(f"trained_answers{sfx}", lambda: {t: {s: exam(G, [q["q"] for q in d[s]]) for s in ("test", "old")}
                                      for t, d in topics.items()})
    rng = random.Random(1)
    sample = {t: rng.sample(ps, min(50, len(ps))) for t, ps in P.items()}
    stage(f"practice_recall{sfx}", lambda: {t: [{"q": x["q"], "a": x["a"], "pred": p}
                                          for x, p in zip(s, exam(G, [x["q"] for x in s]))]
                                      for t, s in sample.items()})
    log("done", secs=round(time.time() - t0))
    return {"out": str(out)}


# ------------------------------------------------------------------ learning to learn (L2L.md)
L2L = VOL / "l2l"


def halo_sft(rows: list, out_dir: Path, seed: int, variant: str = "d") -> str:
    """Halo LoRA SFT on chat rows; returns the saved adapter's directory."""
    import os
    import whitehalo as wh
    found = sorted((out_dir / "adapter").rglob("adapter_config.json"))
    if found:
        return str(found[-1].parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = out_dir / "train.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.chdir("/workspace")
    extra = halo_extra(variant, seed)
    res = wh.sft(wh.InlineConfig(model_name_or_path=MODEL, output_dir=out_dir / "adapter", dataset=(str(data),),
                                 extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extra.items())))
    volume.commit()
    found = sorted((out_dir / "adapter").rglob("adapter_config.json"))
    if res.returncode != 0 or not found:
        raise RuntimeError(f"halo sft exited {res.returncode}; adapter found: {bool(found)}")
    return str(found[-1].parent)


@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=3 * 3600)
def student(name: str, rows: list, quiz: dict, system: str, seed: int = 0, think: int = 300) -> dict:
    """A fresh student: base Inkling + a new Halo LoRA on `rows`, then closed-book answers to every topic's quiz."""
    import time
    t0 = time.time()
    out = L2L / "students" / name
    done = out / "answers.json"
    if done.exists():
        return json.loads(done.read_text())
    adapter = halo_sft(rows, out, seed)
    t1 = time.time()
    G = Gen(adapter=adapter)
    ans = {t: G.think([q["q"] for q in qs], max_new=48, think=think, temperature=0.0, system=system)
           for t, qs in quiz.items()}
    done.write_text(json.dumps(ans, ensure_ascii=False))
    (out / "timing.json").write_text(json.dumps({"train_s": round(t1 - t0), "quiz_s": round(time.time() - t1),
                                                 "rows": len(rows)}))
    volume.commit()
    return ans


@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=2 * 3600)
def policy_sft(name: str, rows: list, seed: int = 0) -> str:
    """Train the study policy (ReST/SEAL step): page prompt -> the study examples that taught the student best."""
    return halo_sft(rows, L2L / "policy" / name, seed, variant="policy")


@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=6 * 3600)
def policy_gen(name: str, policy: str, prompts: list, k: int, think: int = 400, max_new: int = 1100) -> list:
    """k samples per prompt from base + the study LoRA `policy` (a name under /l2l/policy), at temperature 1."""
    out = L2L / "gen" / f"{name}.json"
    if out.exists():
        return json.loads(out.read_text())
    found = sorted((L2L / "policy" / policy / "adapter").rglob("adapter_config.json"))
    G = Gen(adapter=str(found[-1].parent))
    res = [G.think(prompts, max_new=max_new, think=think, temperature=1.0) for _ in range(k)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False))
    volume.commit()
    return res


@app.local_entrypoint()
def policy_main(rows: str, name: str, gen_prompts: str = "", gen_name: str = "", k: int = 4):
    """Train the study policy on `rows` (JSON list), then, if given, sample k candidates for `gen_prompts`."""
    pol = policy_sft.remote(name, json.loads(Path(rows).read_text()))
    print("policy adapter", pol)
    if gen_prompts:   # one container per sample: the same GPU-hours, k times sooner
        prompts = json.loads(Path(gen_prompts).read_text())
        for j in range(k):
            call = policy_gen.spawn(f"{gen_name}-k{j}", name, prompts, 1)
            print("spawned gen", f"{gen_name}-k{j}", call.object_id)


@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=3 * 3600)
def policy_grpo(name: str, groups: list, seed: int = 0, lr: float = 5e-5, epochs: float = 2.0) -> str:
    """The study policy by Halo's offline GRPO: every candidate of a page, weighted by how its measured reward
    compares with the other candidates' (agent-docs/training-methods/grpo/offline.md)."""
    import os
    import whitehalo as wh
    out = L2L / "policy" / name
    found = sorted((out / "adapter").rglob("adapter_config.json"))
    if found:
        return str(found[-1].parent)
    out.mkdir(parents=True, exist_ok=True)
    data = out / "train.jsonl"
    data.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in groups))
    os.chdir("/workspace")
    extra = {
        "pad_token": "<|endoftext|>", "moe_balancing": "none",
        "use_peft": True, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.0,
        "lora_target_modules": r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        "gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "advantage_method": "z_norm", "loss_type": "grpo", "kl_beta": 0.05,
        "max_prompt_length": 2048, "max_completion_length": 1280, "use_chunked_grpo_logprobs": True,
        # first try OOMed at 2 rows/step without checkpointing (139.8 GiB): 1 row, the same 16 rows per update
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16,
        # lr 5e-5 (the full fine-tune level of Halo's recipes) barely moved a LoRA policy: logps flat over 84 steps
        "learning_rate": lr, "lr_scheduler_type": "cosine", "warmup_steps": 3, "num_train_epochs": epochs,
        "logging_steps": 1, "eval_strategy": "no",
        "save_strategy": "steps", "save_steps": 100000, "save_only_model": True, "save_total_limit": 1,
        "report_to": "none", "seed": seed, "dataset_num_proc": 8,
    }
    res = wh.grpo(wh.InlineConfig(model_name_or_path=MODEL, output_dir=out / "adapter", dataset=(str(data),),
                                  extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extra.items())),
                  mode=wh.GrpoMode.OFFLINE)
    volume.commit()
    found = sorted((out / "adapter").rglob("adapter_config.json"))
    if res.returncode != 0 or not found:
        raise RuntimeError(f"halo offline grpo exited {res.returncode}; adapter found: {bool(found)}")
    return str(found[-1].parent)


@app.local_entrypoint()
def grpo_main(groups: str, name: str, gen_prompts: str = "", gen_name: str = "", lr: float = 5e-5,
              epochs: float = 2.0):
    """Offline GRPO study policy, then (optionally) its held-out study material."""
    pol = policy_grpo.remote(name, json.loads(Path(groups).read_text()), 0, lr, epochs)
    print("policy adapter", pol)
    if gen_prompts:
        call = policy_gen.spawn(gen_name, name, json.loads(Path(gen_prompts).read_text()), 1)
        print("spawned gen", gen_name, call.object_id)


@app.local_entrypoint()
def gen_main(policy: str, prompts: str, name: str, k: int = 1):
    """Sample k study sets per prompt from a trained study policy (L3 held-out topics)."""
    ps = json.loads(Path(prompts).read_text())
    for j in range(k):
        call = policy_gen.spawn(name if k == 1 else f"{name}-k{j}", policy, ps, 1)
        print("spawned gen", name, j, call.object_id)


@app.local_entrypoint()
def students_main(jobs: str):
    """Spawn one student per job in a JSON file of [{name, rows, quiz, system, seed}] (written by loop/l2l.py)."""
    for j in json.loads(Path(jobs).read_text()):
        call = student.spawn(j["name"], j["rows"], j["quiz"], j["system"], j.get("seed", 0), j.get("think", 300))
        print("spawned", j["name"], call.object_id)


@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=3 * 3600)
def selftest(probes: dict, system: str, variant: str) -> None:
    """H4 step 2: the round-1 adapter answers paraphrases of its own practice facts, as in the exam."""
    import time
    out = VOL / "m0"
    t0 = time.time()
    found = sorted((out / f"adapter-{variant}").rglob("adapter_config.json"))
    G = Gen(adapter=str(found[-1].parent))
    res = {t: G.think([x["pq"] for x in xs], max_new=48, think=300, temperature=0.0, system=system)
           for t, xs in probes.items()}
    (out / f"selftest-{variant}.json").write_text(json.dumps(res, ensure_ascii=False))
    volume.commit()
    with open(out / "log.jsonl", "a") as f:
        f.write(json.dumps({"t": round(time.time() - t0), "step": f"selftest-{variant}",
                            "n": sum(map(len, res.values()))}) + "\n")
    volume.commit()


@app.local_entrypoint()
def selftest_main(variant: str = "d"):
    here = Path(__file__).parent
    probes = json.loads((here / "runs/h4/probes.json").read_text())
    system = json.loads((here / "runs/m0/inputs.json").read_text())["answer_sys"]
    call = selftest.spawn(probes, system, variant)
    print("spawned", call.object_id)


@app.local_entrypoint()
def main(smoke: bool = False, variant: str = ""):
    inputs = json.loads((Path(__file__).parent / "runs/m0/inputs.json").read_text())
    call = m0.spawn(inputs, smoke=smoke, variant=variant)
    print("spawned", call.object_id)


# ------------------------------------------------------------------ submission: the judges' commands, run on Modal
SUB = VOL / "submit"


@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=3 * 3600)
def evaluate(name: str, eval_src: str, questions: str, adapter: str = "", seeds: str = "0,1,2") -> str:
    """eval/eval.py exactly as the judges run it, on one H200."""
    import subprocess
    out = SUB / "eval" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.py").write_text(eval_src)
    (out / "questions.jsonl").write_text(questions)
    cmd = ["python", str(out / "eval.py"), "--seeds", seeds, "--out", str(out / "result.json")]
    if adapter:
        cmd += ["--adapter", adapter]
    with open(out / "stdout.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    volume.commit()
    if rc != 0:
        raise RuntimeError(f"eval exited {rc}; see {out}/stdout.log")
    return (out / "result.json").read_text()


@app.function(image=image, gpu="H200", volumes={str(VOL): volume}, timeout=3 * 3600)
def retrain(config: str, train: str, eval_src: str, questions: str, name: str = "train") -> str:
    """The submitted Halo config, launched as the README launches it (scripts/training/sft.py), with the dataset read
    from a local copy of the Hugging Face dataset; then the eval on the adapter it saves."""
    import os
    import re
    import subprocess
    out = SUB / name
    found = sorted((out / "adapter").rglob("adapter_config.json"))
    if not found:
        out.mkdir(parents=True, exist_ok=True)
        (out / "train.jsonl").write_text(train)
        cfg = re.sub(r"(?m)^- mutaician/\S+@train$", f"- {out / 'train.jsonl'}", config)
        cfg = re.sub(r"(?m)^output_dir: .*$", f"output_dir: {out / 'adapter'}", cfg)
        (out / "config.yaml").write_text(cfg)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(out / "stdout.log", "w") as log:
            rc = subprocess.run(["python", "scripts/training/sft.py", str(out / "config.yaml")], cwd="/workspace",
                                env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        volume.commit()
        found = sorted((out / "adapter").rglob("adapter_config.json"))
        if rc != 0 or not found:
            raise RuntimeError(f"sft exited {rc}; adapter found: {bool(found)}")
    adapter = str(found[-1].parent)
    call = evaluate.spawn("trained" if name == "train" else f"trained-{name}", eval_src, questions, adapter)
    print("adapter", adapter, "eval", call.object_id)
    return adapter


@app.local_entrypoint()
def submit_main(name: str = "train", base: bool = True):
    here = Path(__file__).parent
    ev, qs = (here / "eval/eval.py").read_text(), (here / "eval/questions.jsonl").read_text()
    if base:
        print("base eval", evaluate.spawn("base", ev, qs).object_id)
    print("retrain", retrain.spawn((here / "configs/inkling2-mini-studies-the-web.yaml").read_text(),
                                   (here / "runs/submit/train.jsonl").read_text(), ev, qs, name).object_id)
