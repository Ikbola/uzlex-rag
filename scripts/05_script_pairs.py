"""Do the same acts exist in both scripts? Use twins to measure transliteration quality."""
import json
import re
import statistics
from collections import Counter, defaultdict

import pandas as pd

from uzlex.normalize import tokens

feat = pd.read_parquet("data/lex_features.parquet", columns=["shard", "row", "script", "word_count"])
info = {(int(s), int(r)): (sc, int(w))
        for s, r, sc, w in zip(feat.shard, feat.row, feat.script, feat.word_count)}
NOTE = re.compile(r"LexUZ\s+(?:sharhi|шарҳи)", re.I)

# pass 1: key = first 25 normalized tokens
keys = defaultdict(lambda: {"Latin": [], "Cyrillic": []})
notes = []
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        sc, wc = info[(d["shard"], d["row"])]
        if sc not in ("Latin", "Cyrillic"):
            continue
        t = d["text"]
        key = " ".join(tokens(" ".join(t.split()[:40]))[:25])
        keys[key][sc].append((d["shard"], d["row"], wc))
        m = NOTE.search(t)
        if m and len(notes) < 150:
            notes.append(t[m.start(): m.start() + 600].replace("\n", " "))

n_cyr = sum(len(v["Cyrillic"]) for v in keys.values())
n_lat = sum(len(v["Latin"]) for v in keys.values())
cyr_twin = sum(len(v["Cyrillic"]) for v in keys.values() if v["Latin"])
lat_twin = sum(len(v["Latin"]) for v in keys.values() if v["Cyrillic"])
print(f"Cyrillic docs: {n_cyr} | with a Latin twin (same first 25 tokens): {cyr_twin / n_cyr:.1%}")
print(f"Latin docs: {n_lat} | with a Cyrillic twin: {lat_twin / n_lat:.1%}")

pairs = [(v["Latin"][0], v["Cyrillic"][0]) for v in keys.values()
         if len(v["Latin"]) == 1 and len(v["Cyrillic"]) == 1]
print("\nunique 1-to-1 pairs:", len(pairs))
ratios = [c[2] / l[2] for l, c in pairs]
print("word-count ratio Cyrillic/Latin: median", round(statistics.median(ratios), 2),
      "| within 0.8-1.25:", f"{sum(0.8 <= r <= 1.25 for r in ratios) / len(ratios):.1%}")

# pass 2: token overlap on pair members
want = {(s, r) for l, c in pairs for (s, r, _) in (l, c)}
tok = {}
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        k = (d["shard"], d["row"])
        if k in want:
            tok[k] = tokens(" ".join(d["text"].split()[:350]))[:300]

overlaps, miss = [], Counter()
for l, c in pairs:
    lat = set(tok[(l[0], l[1])])
    cyr = tok[(c[0], c[1])][:200]
    if not cyr:
        continue
    overlaps.append(sum(t in lat for t in cyr) / len(cyr))
    miss.update(t for t in cyr if t not in lat)
print("\ntransliterated-Cyrillic tokens found in Latin twin: mean",
      f"{statistics.mean(overlaps):.1%}", "| median", f"{statistics.median(overlaps):.1%}")
print("most frequent tokens NOT found (debug targets):")
print(miss.most_common(30))

print("\n--- 'LexUZ sharhi' notes (600 chars) ---")
for n in notes[:3] + notes[-2:]:
    print("•", n)
