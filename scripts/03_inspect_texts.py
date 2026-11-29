"""Structural inspection of the Lex.uz texts. Streams the jsonl (low memory)."""
import json
import re
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq

cat = ["source", "domain", "script"]
m = pq.read_table("data/metadata.parquet",
                  columns=cat + ["word_count", "publication_year", "shard", "row"],
                  read_dictionary=cat).to_pandas()
m = m[(m.source == "Lex.uz") & (m.word_count >= 30)]
meta = {(int(s), int(r)): (str(d), str(sc), y, int(w))
        for s, r, d, sc, y, w in zip(m.shard, m.row, m.domain, m.script,
                                     m.publication_year, m.word_count)}

ART_LAT = re.compile(r"\d+(?:-\d+)?-modda\b", re.I)
ART_CYR = re.compile(r"\d+(?:-\d+)?-модда\b", re.I)
PLACE = re.compile(r"\[[A-Z_]{3,}\]")

rows, place = [], Counter()
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        t = d["text"]
        head2k = t[:2000]
        place.update(PLACE.findall(t))
        dom, sc, yr, wc = meta[(d["shard"], d["row"])]
        rows.append({
            "shard": d["shard"], "row": d["row"], "id": d["id"],
            "domain": dom, "script": sc, "year": yr, "word_count": wc,
            "n_chars": len(t), "n_lines": t.count("\n") + 1,
            "art_lat": len(ART_LAT.findall(t)), "art_cyr": len(ART_CYR.findall(t)),
            "alpha": sum(map(str.isalpha, head2k)) / max(1, len(head2k)),
            "first_line": t.strip().split("\n", 1)[0][:300],
            "head": t[:400],
        })
df = pd.DataFrame(rows)
df["art"] = df.art_lat + df.art_cyr
df.to_parquet("data/lex_features.parquet")

print("docs:", len(df))
print(f"\nmulti-line docs (line breaks preserved): {(df.n_lines > 1).mean():.1%}")
print("median lines per doc:", int(df.n_lines.median()))
print(f"\ndocs with >=1 article marker: {(df.art > 0).mean():.1%}")
long = df[df.word_count >= 2000]
print(f"docs >=2000 words: {len(long)} | with article markers: {(long.art > 0).mean():.1%}"
      f" | median markers: {int(long.art.median())}")
print("\nby script, share with article markers:")
print(df.groupby("script").apply(lambda g: (g.art > 0).mean()).round(3))
print(f"\ntable-like docs (alpha ratio < 0.5 in first 2000 chars): {(df.alpha < 0.5).mean():.1%}")
print("\nplaceholder tokens:", place.most_common(10))
print("\nfirst-line length percentiles:")
print(df.first_line.str.len().quantile([.1, .5, .9]).round(0))

print("\n" + "#" * 70 + "\nRANDOM EXCERPTS (first 400 chars)\n" + "#" * 70)
groups = [("Law", "Latin", df[(df.domain == "Law") & (df.script == "Latin")]),
          ("Law", "Cyrillic", df[(df.domain == "Law") & (df.script == "Cyrillic")]),
          ("non-Law", "any", df[df.domain != "Law"])]
for name, sc, g in groups:
    for _, r in g.sample(2, random_state=3).iterrows():
        print(f"\n[{name} | {r.script} | domain={r.domain} | year={r.year} | "
              f"{r.word_count} words | {r.n_lines} lines | art markers={r.art}]")
        print(r["head"])
