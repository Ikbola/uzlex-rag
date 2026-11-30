"""Write eval questions. A: Latin q -> Latin doc | B: Latin q -> Cyrillic-only doc | C: Cyrillic q -> Latin doc."""
import csv
import json
import os
import random
import re

import pandas as pd
import pyarrow.parquet as pq

from uzlex.normalize import tokens

CAND, OUT, SKIP = "data/eval_candidates.jsonl", "results/eval_questions.csv", "data/eval_skipped.txt"
TARGET = 12
FIELDS = ["bucket", "question", "question_script", "gold_id", "gold_shard", "gold_row",
          "gold_chunk", "doc_script", "year"]
QSCRIPT = {"A": "Latin", "B": "Latin", "C": "Cyrillic"}
REPEAL = re.compile(r"(?:kuchini\s+yo.qotgan\s+deb\s+topish|кучини\s+йўқотган\s+деб\s+топиш)", re.I)
CYR = re.compile(r"[а-яёўқғҳА-ЯЁЎҚҒҲ]")
LAT = re.compile(r"[A-Za-z]")

if not os.path.exists(CAND):
    meta = pq.read_table("data/index_chunks.parquet",
                         columns=["shard", "row", "chunk_idx", "n_words", "script"]).to_pandas()
    keys = pd.read_parquet("data/doc_keys.parquet", columns=["shard", "row", "group_has_latin"])
    meta = meta.merge(keys, on=["shard", "row"])
    meta = meta[meta.n_words >= 120]
    pools = {"A": meta[meta.script == "Latin"],
             "B": meta[(meta.script == "Cyrillic") & ~meta.group_has_latin],
             "C": meta[meta.script == "Latin"]}
    chosen, used = {}, set()
    for n_b, (b, pool) in enumerate(pools.items()):
        pool = pool.sample(frac=1, random_state=11 + n_b).drop_duplicates(["shard", "row"])
        n = 0
        for r in pool.itertuples(index=False):
            k = (int(r.shard), int(r.row))
            if k in used:
                continue
            used.add(k)
            chosen[(k[0], k[1], int(r.chunk_idx))] = b
            n += 1
            if n >= 90:
                break
    found = []
    pf = pq.ParquetFile("data/index_chunks.parquet")
    for batch in pf.iter_batches(batch_size=20000, columns=[
            "shard", "row", "id", "chunk_idx", "text", "script", "year"]):
        for r in batch.to_pandas().itertuples(index=False):
            b = chosen.get((int(r.shard), int(r.row), int(r.chunk_idx)))
            if b and not REPEAL.search(r.text[:600]):
                found.append({"bucket": b, "id": r.id, "shard": int(r.shard), "row": int(r.row),
                              "chunk": int(r.chunk_idx), "script": r.script,
                              "year": None if pd.isna(r.year) else int(r.year), "text": r.text})
    random.Random(3).shuffle(found)
    with open(CAND, "w") as fh:
        for f in found:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")

cands = [json.loads(l) for l in open(CAND)]
skipped = set(open(SKIP).read().split()) if os.path.exists(SKIP) else set()


def load_q():
    if not os.path.exists(OUT):
        return []
    with open(OUT, newline="") as fh:
        return list(csv.DictReader(fh))


def save_q(rows):
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def cid(c):
    return f"{c['shard']}:{c['row']}:{c['chunk']}"


while True:
    qs = load_q()
    counts = {b: sum(q["bucket"] == b for q in qs) for b in "ABC"}
    if all(counts[b] >= TARGET for b in "ABC"):
        print("All buckets complete.")
        break
    done = {f"{q['gold_shard']}:{q['gold_row']}:{q['gold_chunk']}" for q in qs}
    b = min((x for x in "ABC" if counts[x] < TARGET), key=lambda x: counts[x])
    c = next((c for c in cands if c["bucket"] == b and cid(c) not in done
              and cid(c) not in skipped), None)
    if c is None:
        print(f"Out of candidates for bucket {b}.")
        break
    print("\n" + "=" * 70)
    print(f"[{b}] Write a {QSCRIPT[b].upper()}-script question this passage answers.   "
          f"A {counts['A']}/{TARGET}  B {counts['B']}/{TARGET}  C {counts['C']}/{TARGET}")
    print("=" * 70)
    print(c["text"])
    print("-" * 70)
    q = input("question (s = skip, z = undo last, q = quit) > ").strip()
    if q.lower() == "q":
        break
    if q.lower() == "z":
        if qs:
            save_q(qs[:-1])
            print("Removed last question.")
        continue
    if q.lower() == "s" or not q:
        skipped.add(cid(c))
        with open(SKIP, "a") as fh:
            fh.write(cid(c) + "\n")
        continue
    cyr_n, lat_n = len(CYR.findall(q)), len(LAT.findall(q))
    if QSCRIPT[b] == "Latin" and cyr_n > 0:
        print("  Use Latin script for this one.")
        continue
    if QSCRIPT[b] == "Cyrillic" and cyr_n < lat_n:
        print("  Use Cyrillic script for this one.")
        continue
    qt, pt = tokens(q), tokens(c["text"])
    grams = {tuple(pt[i:i + 5]) for i in range(len(pt) - 4)}
    if any(tuple(qt[i:i + 5]) in grams for i in range(len(qt) - 4)):
        if input("  Copies a 5-word phrase from the passage. Keep anyway? [y/N] ").strip().lower() != "y":
            continue
    qs.append({"bucket": b, "question": q, "question_script": QSCRIPT[b], "gold_id": c["id"],
               "gold_shard": c["shard"], "gold_row": c["row"], "gold_chunk": c["chunk"],
               "doc_script": c["script"], "year": c["year"] or ""})
    save_q(qs)
