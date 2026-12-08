"""Vet the exams: keep only questions that test NEW facts that OTHER sources confirm.

Each test question goes through two checks:
  1. novelty (closed book): DeepSeek-V4.1-Flash, whose training data ends in mid-2024 (it says so, and it does not
     know who won the 2026 World Cup), answers without the page. If it is right, the question tests old knowledge
     (e.g. "what technique switches nerve cells on with light? -> optogenetics") and is dropped.
  2. verification (current information): Firecrawl searches the web for the question; a strong model reads the
     results from OTHER sites than the page the question came from and labels the gold answer confirmed,
     contradicted or not_found. No model we can call knows these 2026 events, so retrieval is how the checker
     gets current information.
Vetted = novel and confirmed. Writes runs/vet/<topic>.json and runs/vet/summary.json.

  .venv/bin/python -m loop.vet
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

from loop.common import BASETEN_URL, Run, examiner, parse_json, web_search
from loop.smoke import judge

TOPICS = {"riemann": "qa-riemann", "worldcup": "qa-worldcup", "nobelmed": "qa-nobelmed"}
VERIFIER = os.environ.get("VERIFIER_MODEL", "zai-org/GLM-5.4")   # Kimi-K3.1-Pro: minutes per check, sometimes empty
N_SOURCES = 3
WINDOW = 1200


def domain(url: str | None) -> str:
    host = urlparse(url or "").netloc.lower()
    return host[4:] if host.startswith("www.") else host


def excerpts(md: str, q: str, a: str) -> str:
    """Up to two windows of the page around the answer's (or else the question's) longest words."""
    words = sorted({w for w in re.findall(r"\w{4,}", a)}, key=len, reverse=True) or \
        sorted({w for w in re.findall(r"\w{5,}", q)}, key=len, reverse=True)
    spans = []
    for w in words[:3]:
        m = re.search(re.escape(w), md, re.IGNORECASE)
        if m:
            s = max(0, m.start() - WINDOW // 2)
            if not any(abs(s - t) < WINDOW for t in spans):
                spans.append(s)
        if len(spans) == 2:
            break
    return "\n...\n".join(md[s:s + WINDOW] for s in sorted(spans)) if spans else md[:WINDOW * 2]


def fold(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def grounded(answer: str, text: str) -> bool:
    """The gold answer's key words (4+ letters, or any number) appear in the text the verifier was shown."""
    words = [w for w in re.findall(r"\w+", fold(answer)) if len(w) >= 4 or w.isdigit()] or re.findall(r"\w+", fold(answer))
    t = fold(text)
    return bool(words) and sum(w[:6] in t for w in words) >= max(1, (len(words) + 1) // 2)


def novelty(run: Run, qs: list[dict]) -> list[str]:
    ask = lambda q: examiner(run, "Answer from memory only (closed book) with a short answer: a name, number, date or "
                                  "short phrase. If you do not know, answer exactly: unknown.\nQuestion: " + q["q"],
                             max_tokens=4000, kind="novelty").strip()
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(ask, qs))


def verify(run: Run, q: dict, source_domain: str) -> dict:
    from openai import OpenAI
    hits = [h for h in web_search(run, f"{q['q']} {q['a']}"[:300], limit=N_SOURCES + 2)
            if domain(h["url"]) and domain(h["url"]) != source_domain and "youtube" not in domain(h["url"])
            and h["markdown"]][:N_SOURCES]
    if not hits:
        return {"verdict": "not_found", "sources": [], "evidence": ""}
    shown = [excerpts(h["markdown"], q["q"], q["a"]) for h in hits]
    docs = "\n\n".join(f"[{i}] {h['url']}\n{x}" for i, (h, x) in enumerate(zip(hits, shown)))
    prompt = f"""You check one exam fact against independent web sources. Use ONLY the sources below, not your memory
(they may report events after your training data).
Question: {q['q']}
Gold answer: {q['a']}
Label the gold answer:
- "confirmed": a source states it (same meaning, possibly different wording)
- "contradicted": a source states a different answer to the question
- "not_found": the sources do not settle it
JSON only: {{"verdict": "...", "source": <index or null>, "evidence": "<short quote from that source>"}}

SOURCES:
{docs}"""

    def call():
        c = OpenAI(base_url=BASETEN_URL, api_key=os.environ["BASETEN_API_KEY"], max_retries=8, timeout=600)
        for _ in range(3):   # an empty reply (all reasoning, no answer) is retried, never cached
            r = c.chat.completions.create(model=VERIFIER, max_tokens=8000, temperature=0,
                                          messages=[{"role": "user", "content": prompt}])
            if r.choices[0].message.content:
                return r.choices[0].message.content
        raise RuntimeError("verifier gave no answer")
    try:
        v = parse_json(run.cached("verify", VERIFIER + "\n" + prompt, call))
        v = v if isinstance(v, dict) else {}
    except (ValueError, RuntimeError):
        v = {}
    verdict = v.get("verdict") if v.get("verdict") in ("confirmed", "contradicted", "not_found") else "not_found"
    src = v.get("source")
    ok_src = isinstance(src, int) and 0 <= src < len(hits)
    if verdict == "confirmed" and not (ok_src and grounded(q["a"], shown[src])):
        verdict = "not_found"   # the model said confirmed, but the cited source never states the answer
    return {"verdict": verdict, "evidence": str(v.get("evidence", ""))[:300],
            "url": hits[src]["url"] if ok_src else None,
            "sources": [h["url"] for h in hits]}


def main():
    vet = Run("vet")
    summary = {}
    for t, src in TOPICS.items():
        s = Run(src)
        Q, pages = s.load("questions.json"), s.load("pages.json")
        qs = Q["test"]
        run = Run(f"vet-{t}")
        closed = novelty(run, qs)
        known = judge(run, qs, closed)
        with ThreadPoolExecutor(4) as ex:
            checks = list(ex.map(lambda q: verify(run, q, domain(pages[q["page"]].get("url"))), qs))
        rows = [{"i": i, "q": q["q"], "a": q["a"], "type": q.get("type"), "page": q["page"],
                 "closed_book": c, "known_before": k, **v, "vetted": (not k) and v["verdict"] == "confirmed"}
                for i, (q, c, k, v) in enumerate(zip(qs, closed, known, checks))]
        vet.save(f"{t}.json", rows)
        summary[t] = {"questions": len(rows), "known_before": sum(r["known_before"] for r in rows),
                      "confirmed": sum(r["verdict"] == "confirmed" for r in rows),
                      "contradicted": sum(r["verdict"] == "contradicted" for r in rows),
                      "not_found": sum(r["verdict"] == "not_found" for r in rows),
                      "vetted": sum(r["vetted"] for r in rows)}
        vet.log("vet", topic=t, **summary[t])
    vet.save("summary.json", summary)


if __name__ == "__main__":
    main()
