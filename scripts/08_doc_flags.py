"""Per-document flags: lost-force status, Russian-only text, Cyrillic duplicates of Latin docs."""
import json
import random
import re
from collections import defaultdict

import pandas as pd

from uzlex.normalize import tokens

feat = pd.read_parquet("data/lex_features.parquet",
                       columns=["shard", "row", "id", "script", "year", "word_count"])
info = {(int(s), int(r)): (i, sc, y, int(w))
        for s, r, i, sc, y, w in zip(feat.shard, feat.row, feat.id, feat.script,
                                     feat.year, feat.word_count)}

NOTE = re.compile(r"LexUZ\s+(?:sharhi|шарҳи)", re.I)
LOST = re.compile(r"(?:asosan|асосан)\s+[^.]{0,60}?(?:kuchini\s+yo.qot|кучини\s+йўқот)", re.I)
RU_TEXT = re.compile(r"(?:matni|матни)\s+(?:rus\s+tilida|рус\s+тилида)\s+(?:berilgan|берилган)", re.I)

rows, other_notes = [], []
keys = defaultdict(lambda: {"Latin": [], "Cyrillic": []})
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        i, sc, yr, wc = info[(d["shard"], d["row"])]
        t = d["text"]
        h = t[:3000]
        m = NOTE.search(h)
        lost = bool(LOST.search(h))
        if m and not lost and len(other_notes) < 300:
            other_notes.append(h[m.start(): m.start() + 400].replace("\n", " "))
        rows.append({"shard": d["shard"], "row": d["row"], "id": i, "script": sc,
                     "year": yr, "word_count": wc, "note": bool(m), "lost_force": lost,
                     "ru_text_note": bool(RU_TEXT.search(t)),
                     "cyr_dup": False, "twin_id": None})
        if sc in ("Latin", "Cyrillic"):
            key = " ".join(tokens(" ".join(t.split()[:40]))[:25])
            keys[key][sc].append(len(rows) - 1)

for v in keys.values():
    if len(v["Latin"]) == 1 and len(v["Cyrillic"]) == 1:
        c, l = v["Cyrillic"][0], v["Latin"][0]
        rows[c]["cyr_dup"] = True
        rows[c]["twin_id"] = rows[l]["id"]

df = pd.DataFrame(rows)
df.to_parquet("data/doc_flags.parquet")

print("docs:", len(df))
print(f"\nLexUZ note present: {df.note.mean():.1%}")
print(df.groupby("script").note.mean().round(3).to_string())
print(f"\namong docs with a note: lost-force sentence matched {df[df.note].lost_force.mean():.1%}")
print(f"lost_force overall: {df.lost_force.sum()} docs ({df.lost_force.mean():.1%})")

df["yb"] = pd.cut(df.year, [0, 2000, 2010, 2020, 2100],
                  labels=["<=2000", "2001-2010", "2011-2020", "2021+"]).astype(object)
df["yb"] = df.yb.where(df.year.notna(), "unknown")
print("\nlost_force share by publication year:")
print(df.groupby("yb").lost_force.agg(["mean", "size"]).round(3).to_string())

short = df.word_count <= 120
print(f"\nlost_force and <=120 words (likely stubs): {(df.lost_force & short).sum()}")
print(f"ru_text_note: {df.ru_text_note.sum()} | of those <=120 words: {(df.ru_text_note & short).sum()}"
      f" | also lost_force: {(df.ru_text_note & df.lost_force).sum()}")
print(f"cyr_dup (Cyrillic doc with one Latin twin): {df.cyr_dup.sum()}")
cand = ~df.lost_force & ~df.cyr_dup & ~df.ru_text_note
print(f"\nremaining if we exclude lost_force, cyr_dup and ru_text_note: {cand.sum()} docs"
      f" ({cand.mean():.1%})")

print("\n--- notes that did NOT match the lost-force sentence ---")
for n in random.Random(5).sample(other_notes, min(6, len(other_notes))):
    print("•", n)
