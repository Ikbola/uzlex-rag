"""Is the Cyrillic layer trustworthy? Russian-text check + held-out transliteration check."""
import json
import re
import statistics
from collections import Counter, defaultdict

import pandas as pd

from uzlex.normalize import tokens

feat = pd.read_parquet("data/lex_features.parquet", columns=["shard", "row", "script"])
info = {(int(s), int(r)): sc for s, r, sc in zip(feat.shard, feat.row, feat.script)}
UZ = set("ўқғҳЎҚҒҲ")
CYR = re.compile(r"[а-яёўқғҳА-ЯЁЎҚҒҲ]")
RU_NOTE = re.compile(r"рус\s+тил", re.I)

keys = defaultdict(lambda: {"Latin": [], "Cyrillic": []})
n_cyr = n_enough = n_nouz = n_ru = n_note = 0
ru_examples, note_ctx = [], []
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        sc = info[(d["shard"], d["row"])]
        if sc not in ("Latin", "Cyrillic"):
            continue
        t = d["text"]
        key = " ".join(tokens(" ".join(t.split()[:40]))[:25])
        keys[key][sc].append((d["shard"], d["row"]))
        if sc == "Cyrillic":
            n_cyr += 1
            h = t[:1500]
            if len(CYR.findall(h)) >= 200:
                n_enough += 1
                if not any(c in UZ for c in h):
                    n_nouz += 1
                    if h.count("ы") >= 3:
                        n_ru += 1
                        if len(ru_examples) < 3:
                            ru_examples.append(h[:200].replace("\n", " "))
            m = RU_NOTE.search(t)
            if m:
                n_note += 1
                if len(note_ctx) < 4:
                    note_ctx.append(t[max(0, m.start() - 80): m.end() + 80].replace("\n", " "))

print(f"Cyrillic docs: {n_cyr} | with >=200 Cyrillic letters in first 1500 chars: {n_enough}")
print(f"  of those, no Uzbek-specific letters: {n_nouz} ({n_nouz / n_enough:.1%})")
print(f"  of those, also >=3 'ы' (likely Russian): {n_ru} ({n_ru / n_enough:.1%})")
for e in ru_examples:
    print("  •", e)
print(f"\nCyrillic docs containing 'рус тил...': {n_note}")
for c in note_ctx:
    print("  •", c)

pairs = [(v["Latin"][0], v["Cyrillic"][0]) for v in keys.values()
         if len(v["Latin"]) == 1 and len(v["Cyrillic"]) == 1]
want_c = {c for _, c in pairs}
want_l = {l for l, _ in pairs}
ctoks, lset = {}, {}
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        k = (d["shard"], d["row"])
        if k in want_c:
            ctoks[k] = tokens(" ".join(d["text"].split()[:450]))[:400]
        elif k in want_l:
            lset[k] = set(tokens(d["text"]))

elig = [(l, c) for l, c in pairs if len(ctoks[c]) >= 400]
print(f"\npairs with >=400 Cyrillic tokens: {len(elig)} (of {len(pairs)})")
for name, lo, hi in [("tokens 0-200 (looked at while debugging)", 0, 200),
                     ("tokens 200-400 (HELD OUT)", 200, 400)]:
    vals, miss = [], Counter()
    for l, c in elig:
        ct, ls = ctoks[c][lo:hi], lset[l]
        ok = [t in ls for t in ct]
        vals.append(sum(ok) / len(ct))
        miss.update(t for t, o in zip(ct, ok) if not o)
    print(f"\n{name} vs FULL Latin twin: mean {statistics.mean(vals):.1%}"
          f" | median {statistics.median(vals):.1%}")
    print("  top misses:", miss.most_common(25))
