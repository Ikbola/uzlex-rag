"""Import drafted questions (any bucket) with the same checks scripts/10b applies.
Usage: PYTHONPATH=. python scripts/10c_import_questions.py results/drafted_X.csv"""
import csv
import json
import os
import re
import sys

from uzlex.normalize import tokens

OUT = "results/eval_questions.csv"
PROVENANCE = "results/eval_questions_claude_drafted.txt"
TARGET = 12
FIELDS = ["bucket", "question", "question_script", "gold_id", "gold_shard", "gold_row",
          "gold_chunk", "doc_script", "year"]
QSCRIPT = {"A": "Latin", "B": "Latin", "C": "Cyrillic"}
CYR = re.compile(r"[а-яёўқғҳА-ЯЁЎҚҒҲ]")
LAT = re.compile(r"[A-Za-z]")

cands = {}
for line in open("data/eval_candidates.jsonl"):
    c = json.loads(line)
    cands[f"{c['shard']}:{c['row']}:{c['chunk']}"] = c

existing = []
if os.path.exists(OUT):
    with open(OUT, newline="") as fh:
        existing = list(csv.DictReader(fh))
have = {f"{q['gold_shard']}:{q['gold_row']}:{q['gold_chunk']}" for q in existing}

added = []
with open(sys.argv[1], newline="") as fh:
    for row in csv.DictReader(fh):
        cid, q = row["chunk_id"].strip(), row["question"].strip()
        c = cands.get(cid)
        if c is None:
            print("UNKNOWN chunk, skipped:", cid)
            continue
        b = c["bucket"]
        if cid in have:
            print("already present, skipped:", cid)
            continue
        if sum(x["bucket"] == b for x in existing) >= TARGET:
            print(f"bucket {b} already full, skipped:", cid)
            continue
        cyr_n, lat_n = len(CYR.findall(q)), len(LAT.findall(q))
        if QSCRIPT[b] == "Latin" and cyr_n > 0:
            print(f"bucket {b} needs Latin script, skipped:", cid)
            continue
        if QSCRIPT[b] == "Cyrillic" and cyr_n < lat_n:
            print(f"bucket {b} needs Cyrillic script, skipped:", cid)
            continue
        qt, pt = tokens(q), tokens(c["text"])
        grams = {tuple(pt[i:i + 5]) for i in range(len(pt) - 4)}
        if any(tuple(qt[i:i + 5]) in grams for i in range(len(qt) - 4)):
            print("COPIES a 5-word phrase from the passage, skipped:", cid)
            continue
        existing.append({"bucket": b, "question": q, "question_script": QSCRIPT[b],
                         "gold_id": c["id"], "gold_shard": c["shard"], "gold_row": c["row"],
                         "gold_chunk": c["chunk"], "doc_script": c["script"],
                         "year": c["year"] or ""})
        added.append(cid)
        have.add(cid)

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(existing)
with open(PROVENANCE, "a") as fh:
    fh.write("".join(c + "\n" for c in added))

print(f"imported {len(added)} questions")
for b in "ABC":
    print(f"bucket {b}: {sum(q['bucket'] == b for q in existing)}")
