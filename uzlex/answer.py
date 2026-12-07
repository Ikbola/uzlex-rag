import functools, hashlib, json, os, re, time
from uzlex.retriever import Retriever

PROVIDER = os.environ.get("UZLEX_PROVIDER", "anthropic")   # anthropic | gemini | openai
MODEL = os.environ.get("UZLEX_MODEL", "claude-sonnet-5-5" if PROVIDER == "anthropic" else "")
FALLBACKS = [m.strip() for m in os.environ.get("UZLEX_FALLBACKS", "").split(",") if m.strip()]
CACHE = "data/answer_cache.jsonl"
RETRYABLE = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "rate limit", "Rate limit",
             "overloaded", "empty response")

SYSTEM = """You answer questions about Uzbek legislation using ONLY the numbered sources provided.
Rules:
- Reply in the same language and script as the question (Uzbek Latin, Uzbek Cyrillic, ...).
- Write the whole answer in ONE script. If the sources are in the other script, translate or transliterate
  the information; never mix Latin and Cyrillic letters inside one word.
- The first line of your reply must be exactly 'STATUS: ANSWERED' or 'STATUS: NOT_FOUND'.
- If the sources do not contain the answer, use NOT_FOUND and say briefly what is missing. Never answer from outside knowledge.
- Do not expand or explain an abbreviation unless a source itself does; keep it as written.
- After each claim, cite the supporting source like [2]. Cite only sources that really support the claim.
- Sources are fragments of laws and decrees from a fixed snapshot; they can be old or since amended. Mention the source's year when giving a rule, and never claim that a rule is currently in force.
- Give numbers, dates and deadlines exactly as the source states them.
- This is information, not legal advice."""


@functools.lru_cache(maxsize=1)
def _client():
    if PROVIDER == "anthropic":
        import anthropic
        return anthropic.Anthropic()                      # ANTHROPIC_API_KEY
    if PROVIDER == "gemini":
        from google import genai
        return genai.Client()                             # GEMINI_API_KEY
    if PROVIDER == "openai":
        from openai import OpenAI                         # Groq / OpenRouter / ...
        return OpenAI(base_url=os.environ["UZLEX_BASE_URL"], api_key=os.environ["UZLEX_API_KEY"])
    raise ValueError(f"unknown UZLEX_PROVIDER: {PROVIDER}")


def _call(model, system, user):
    """One attempt -> (text, input_tokens, output_tokens)."""
    c = _client()
    if PROVIDER == "anthropic":
        r = c.messages.create(model=model, max_tokens=4096, system=system,
                              messages=[{"role": "user", "content": user}])
        blocks = [b.text for b in r.content if getattr(b, "type", "") == "text"]
        if r.stop_reason == "max_tokens":
            raise RuntimeError("truncated: max_tokens (thinking used the output budget)")
        text, tin, tout = "".join(blocks).strip(), r.usage.input_tokens, r.usage.output_tokens
    elif PROVIDER == "gemini":
        from google.genai import types
        r = c.models.generate_content(
            model=model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=8192))
        u = r.usage_metadata
        if r.candidates and "MAX_TOKENS" in str(r.candidates[0].finish_reason):
            raise RuntimeError("truncated: MAX_TOKENS (thinking used the output budget)")
        text, tin, tout = (r.text or "").strip(), u.prompt_token_count, u.candidates_token_count
    else:
        r = c.chat.completions.create(
            model=model, max_tokens=800,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        text, tin, tout = r.choices[0].message.content.strip(), r.usage.prompt_tokens, r.usage.completion_tokens
    if not text:
        raise RuntimeError("empty response")
    return text, tin, tout


def _cache_get(key):
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf-8"):
            d = json.loads(line)
            if d["key"] == key:
                return d["text"], d["tin"], d["tout"], d["model"] + " (cached)"
    return None


def _cache_put(key, text, tin, tout, model):
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(key=key, text=text, tin=tin, tout=tout, model=model), ensure_ascii=False) + "\n")


def _complete(system, user, fast=False):
    """-> (text, in_tokens, out_tokens, model_used). Cached; retries; falls back to other models."""
    if not MODEL:
        raise SystemExit("Set UZLEX_MODEL to a model name your provider offers.")
    key = hashlib.sha256(f"{PROVIDER}|{MODEL}|{system}|{user}".encode()).hexdigest()
    hit = _cache_get(key)
    if hit:
        return hit
    last = None
    for model in ([MODEL] if fast else [MODEL] + FALLBACKS):
        for attempt in range(1 if fast else 3):
            try:
                text, tin, tout = _call(model, system, user)
                _cache_put(key, text, tin, tout, model)
                return text, tin, tout, model
            except Exception as e:
                last = e
                if not any(s in str(e) for s in RETRYABLE):
                    raise
                if not fast and attempt < 2:
                    wait = 60 if "429" in str(e) else 10 * 3 ** attempt
                    print(f"  ({model}: {str(e)[:60]}... waiting {wait}s)", flush=True)
                    time.sleep(wait)
        print(f"  ({model} still unavailable; trying next model)", flush=True)
    raise last


def mixed_words(text):
    """Count words that contain both Cyrillic and Latin letters."""
    return sum(1 for w in re.findall(r"\w+", text)
               if re.search("[\u0400-\u04FF]", w) and re.search("[A-Za-z]", w))


def _script_line(question):
    """Tell the model explicitly which script to answer in (decided in code, not guessed by the model)."""
    import re as _re
    cyr = len(_re.findall("[\u0400-\u04FF]", question))
    lat = len(_re.findall("[A-Za-z]", question))
    name = "Cyrillic" if cyr > lat else "Latin"
    return (f"\n\nThe question is written in {name} script. Write your entire answer in {name} script only, "
            "including any glosses or quoted terms; never put letters of the other script inside a word. Every word, including ordinary words that appear in the sources in the other script, must be written in that script.")


def _mixed_list(text):
    """Words that contain both Cyrillic and Latin letters (a model artifact)."""
    import re as _re
    return [w for w in _re.findall(r"\w+", text)
            if _re.search("[\u0400-\u04FF]", w) and _re.search("[A-Za-z]", w)]


def _foreign_list(text, question):
    """Words written in the wrong script for this question, including whole foreign-script words.
    All-caps abbreviations (LBH, DUK) are allowed."""
    import re as _re
    cyr_q = len(_re.findall("[\u0400-\u04FF]", question)) > len(_re.findall("[A-Za-z]", question))
    pat = "[A-Za-z]" if cyr_q else "[\u0400-\u04FF]"
    return [w for w in _re.findall(r"\w+", text) if _re.search(pat, w) and not (len(w) >= 2 and w.isupper())]


def build_prompt(question, sources):
    parts = [f"QUESTION: {question}", "", "SOURCES:"]
    for s in sources:
        year = s["year"] or "year unknown"
        parts.append(f"[{s['n']}] doc {s['doc']} | {year} | chunk {s['chunk'] + 1} of {s['n_chunks']}")
        parts.append(s["text"])
        parts.append("")
    return "\n".join(parts)


class Answerer:
    def __init__(self, retriever=None, n_sources=6):
        self.R = retriever or Retriever()
        self.n_sources = n_sources

    def answer(self, question, cards=None, fast=False):
        cards = (cards if cards is not None else self.R.search(question, k=self.n_sources))[:self.n_sources]
        sources = [dict(c, n=i, text=self.R.T[c["key"]]) for i, c in enumerate(cards, 1)]
        user = build_prompt(question, sources) + _script_line(question)
        raw, tin, tout, model = _complete(SYSTEM, user, fast)
        bad, retried = _foreign_list(raw, question), False
        if bad and not fast:  # one corrective retry; keep whichever answer has fewer mixed-script words
            retried = True
            fix = (f"\n\nPREVIOUS ANSWER:\n{raw}\n\nThe previous answer used the wrong script (or mixed scripts) in "
                   f"these words: {', '.join(bad)}. Write the answer again (same format, STATUS line first), "
                   "with every word written in the question's script.")
            raw2, tin2, tout2, model2 = _complete(SYSTEM, user + fix)
            tin, tout = tin + tin2, tout + tout2
            if len(_foreign_list(raw2, question)) < len(bad):
                raw, model = raw2, model2
        first, _, body = raw.partition("\n")
        status = "NOT_FOUND" if "NOT_FOUND" in first else ("ANSWERED" if "ANSWERED" in first else "UNPARSED")
        body = body.strip() if status != "UNPARSED" else raw
        cited = sorted({int(x) for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", body)
                        for x in re.split(r"\s*,\s*", grp)})
        return dict(retried=retried, script_warning=bool(_foreign_list(raw, question)), question=question, status=status, answer=body, cited=cited,
                    invalid_citations=[n for n in cited if not 1 <= n <= len(sources)],
                    sources=sources, tokens=(tin, tout), model=model,
                    mixed_script_words=mixed_words(body))
