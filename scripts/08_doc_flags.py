"""Per-document flags: note category / lost-force status, Russian-only text, Cyrillic twins."""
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

NOTE = re.compile(r"LexUZ\s*(?:sharhi|шарҳи)", re.I)
LOSTP = re.compile(r"(?:kuchini|кучини)\s*(?:yo.qot|йўқот)", re.I)
DEREG = re.compile(r"(?:reyestr|реестр)\w*\s*(?:chiqar|чиқар)", re.I)
RU_TEXT = re.compile(r"(?:rus|рус)\s*(?:tilida|тилида)\s*(?:berilgan|берилган)", re.I)
SEE = re.compile(r"(?:qarang|қаранг)", re.I)
WIN = 700

rows, other_notes, orphans = [], [], []
keys = defaultdict(lambda: {"Latin": [], "Cyrillic": []})
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        i, sc, yr, wc = info[(d["shard"], d["row"])]
        t = d["text"]
        h = t[:3000]
        m = NOTE.search(h)
        cat = "none"
        if m:
            win = h[m.start(): m.start() + WIN]
            if LOSTP.search(win):
                cat = "lost"
            elif DEREG.search(win):
                cat = "dereg"
            elif RU_TEXT.search(win):
                cat = "ru_text"
            elif SEE.search(win):
                cat = "see_also"
            else:
                cat = "other"
                if len(other_notes) < 300:
                    other_notes.append(win[:350].replace("\n", " "))
        else:
            o = LOSTP.search(h)
            if o and len(orphans) < 300:
                orphans.append(h[max(0, o.start() - 120): o.end() + 80].replace("\n", " "))
        rows.append({"shard": d["shard"], "row": d["row"], "id": i, "script": sc,
                     "year": yr, "word_count": wc, "note_cat": cat,
                     "lost_force": cat in ("lost", "dereg"),
                     "ru_text_note": bool(RU_TEXT.search(t)),
                     "orphan_lost_phrase": (m is None and bool(LOSTP.search(h))),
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
df["yb"] = pd.cut(df.year, [0, 2000, 2010, 2020, 2100],
                  labels=["<=2000", "2001-2010", "2011-2020", "2021+"]).astype(object)
df["yb"] = df.yb.where(df.year.notna(), "unknown")

has_note = df.note_cat != "none"
print("docs:", len(df))
print(f"docs with a LexUZ note: {has_note.sum()} ({has_note.mean():.1%})")
print("\nnote share by year bucket:")
print(df.groupby("yb").apply(lambda g: (g.note_cat != "none").mean()).round(3).to_string())
print("\nnote categories (among docs with a note):")
print(df[has_note].note_cat.value_counts().to_string())
print(f"\nlost_force (lost + dereg): {df.lost_force.sum()} ({df.lost_force.mean():.1%})")
print("lost_force share by year bucket:")
print(df.groupby("yb").lost_force.agg(["mean", "size"]).round(3).to_string())
short = df.word_count <= 120
print(f"\nlost_force and <=120 words: {(df.lost_force & short).sum()}")
print(f"ru_text_note anywhere: {df.ru_text_note.sum()} | <=120 words: {(df.ru_text_note & short).sum()}"
      f" | also lost_force: {(df.ru_text_note & df.lost_force).sum()}")
print(f"orphans (lost-force phrase in first 3000 chars, no note marker): "
      f"{df.orphan_lost_phrase.sum()}")
print(f"cyr_dup: {df.cyr_dup.sum()}")
cand = ~df.lost_force & ~df.cyr_dup & ~df.ru_text_note
print(f"\nremaining if we exclude lost_force, cyr_dup, ru_text_note: {cand.sum()}"
      f" ({cand.mean():.1%})")

rng = random.Random(5)
print("\n--- notes in category 'other' ---")
for n in rng.sample(other_notes, min(5, len(other_notes))):
    print("•", n)
print("\n--- orphan lost-force phrases (no note marker) ---")
for n in rng.sample(orphans, min(5, len(orphans))):
    print("•", n)
