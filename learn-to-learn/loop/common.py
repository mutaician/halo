"""Shared pieces of the learn-from-the-web loop: config, the learner model, the examiner, the web, logging.

Every external call (web, examiner) is cached on disk under runs/<run>/cache, so a run can be replayed
without the internet and without spending credits twice.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

HALO = Path(__file__).resolve().parent.parent
load_dotenv(HALO / ".env")

LEARNER_PATH = os.environ.get("LEARNER_PATH", str(HALO / "models" / "Qwen3-1.7B"))
EXAMINER_MODEL = os.environ.get("EXAMINER_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
BASETEN_URL = "https://inference.baseten.co/v1"


# ---------- run directory and logging ----------
class Run:
    def __init__(self, name: str):
        self.dir = HALO / "runs" / name
        (self.dir / "cache").mkdir(parents=True, exist_ok=True)

    def path(self, rel: str) -> Path:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save(self, rel: str, obj):
        self.path(rel).write_text(json.dumps(obj, indent=1, ensure_ascii=False))

    def load(self, rel: str):
        p = self.dir / rel
        return json.loads(p.read_text()) if p.exists() else None

    def log(self, step: str, **kw):
        rec = {"t": time.strftime("%H:%M:%S"), "step": step, **kw}
        with open(self.dir / "log.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{rec['t']}] {step}: " + ", ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    def cached(self, kind: str, key: str, fn):
        """Return fn() cached on disk by (kind, key)."""
        h = hashlib.sha256(key.encode()).hexdigest()[:20]
        p = self.dir / "cache" / f"{kind}-{h}.json"
        if p.exists():
            return json.loads(p.read_text())["value"]
        value = fn()
        p.write_text(json.dumps({"key": key, "value": value}, ensure_ascii=False))
        return value


# ---------- the learner (local HF model, optionally with a LoRA adapter) ----------
class Learner:
    def __init__(self, adapter: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(LEARNER_PATH)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(LEARNER_PATH, torch_dtype=torch.bfloat16, device_map="cuda")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def chat(self, prompts: list[str], max_new_tokens: int = 512, temperature: float = 0.0, system: str | None = None,
             batch_size: int = 8) -> list[str]:
        """Batched chat completion with thinking off (Qwen3 `enable_thinking=False`) and a hard token cap."""
        import torch
        out = []
        for i in range(0, len(prompts), batch_size):
            msgs = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
                    for p in prompts[i:i + batch_size]]
            texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                     for m in msgs]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                          temperature=temperature if temperature > 0 else None, top_p=None, top_k=None,
                                          pad_token_id=self.tok.pad_token_id)
            out += [self.tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]
        return out


# ---------- the examiner (Baseten Model APIs, OpenAI-compatible) ----------
def examiner(run: Run, prompt: str, max_tokens: int = 16000, kind: str = "examiner") -> str:
    from openai import OpenAI
    client = OpenAI(base_url=BASETEN_URL, api_key=os.environ["BASETEN_API_KEY"], max_retries=8, timeout=600)

    def call():
        r = client.chat.completions.create(model=EXAMINER_MODEL, max_tokens=max_tokens, temperature=0.2,
                                           messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
    return run.cached(kind, EXAMINER_MODEL + "\n" + prompt, call)


def parse_json(text: str):
    """Pull the first JSON object or array out of a model reply (code fences and prose tolerated)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    cand = m.group(1) if m else text
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = cand.find(opener), cand.rfind(closer)
        if i >= 0 and j > i:
            try:
                return json.loads(cand[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON in reply: {text[:300]!r}")


# ---------- the web (Firecrawl), cached ----------
def web_search(run: Run, query: str, limit: int = 5) -> list[dict]:
    """Search and scrape the top results to markdown. Returns [{url, title, markdown}]."""
    from firecrawl import Firecrawl
    fc = Firecrawl(api_key=os.environ["FIRECRAWL_API_KEY"])

    def call():
        for attempt in range(12):   # the plan allows ~10 searches a minute: wait out the limit and retry
            try:
                res = fc.search(query, limit=limit, scrape_options={"formats": ["markdown"], "onlyMainContent": True})
                break
            except Exception as e:
                if "Rate limit" not in str(e) or attempt == 11:
                    raise
                m = re.search(r"retry after (\d+)s", str(e))
                time.sleep(int(m.group(1)) + 2 if m else 30)
        items = getattr(res, "web", None) or (res.get("web") if isinstance(res, dict) else None) or []
        pages = []
        for it in items:
            d = it if isinstance(it, dict) else it.model_dump()
            md = d.get("markdown") or ""
            meta = d.get("metadata") or {}
            pages.append({"url": d.get("url") or meta.get("sourceURL") or meta.get("url"),
                          "title": d.get("title") or meta.get("title"), "markdown": md})
        return pages
    return run.cached("web", f"{query}|{limit}", call)


# ---------- grading ----------
def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s.%-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match(pred: str, gold: str) -> bool:
    """Lenient rule match: the normalised gold appears in the normalised prediction, or every number matches."""
    p, g = norm(pred), norm(gold)
    if g and g in p:
        return True
    gn, pn = re.findall(r"\d+(?:\.\d+)?", g), re.findall(r"\d+(?:\.\d+)?", p)
    return bool(gn) and all(x in pn for x in gn) and len(gn) == len(set(gn))
