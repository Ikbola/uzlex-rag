"""Fetch full text of the Lex.uz slice (>=30 words), reading only the row groups needed."""
import bisect
import json
import os
from collections import defaultdict

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "Digitaluz/uzbek-language-corpus"
OUT = "data/lex_texts.jsonl"
files = [l.strip() for l in open("results/shard_files.txt") if l.strip()]

m = pq.read_table("data/metadata.parquet",
                  columns=["source", "word_count", "shard", "row"],
                  read_dictionary=["source"]).to_pandas()
lex = m[(m.source == "Lex.uz") & (m.word_count >= 30)]
wc = {(int(s), int(r)): int(w) for s, r, w in zip(lex.shard, lex.row, lex.word_count)}
print("target docs:", len(wc))

done = set()
if os.path.exists(OUT):
    with open(OUT) as fh:
        for line in fh:
            d = json.loads(line)
            done.add((d["shard"], d["row"]))
todo = [k for k in wc if k not in done]
print("already fetched:", len(done), "| to fetch:", len(todo))

by_shard = defaultdict(list)
for s, r in todo:
    by_shard[s].append(r)

fs = HfFileSystem()
plan = []  # (shard, file, row_group, group_start_row, [rows], text_bytes)
for shard, rows in sorted(by_shard.items()):
    f = files[shard]
    with fs.open(f"datasets/{REPO}/{f}", "rb") as fh:
        md = pq.ParquetFile(fh).metadata
    starts, acc = [], 0
    for i in range(md.num_row_groups):
        starts.append(acc)
        acc += md.row_group(i).num_rows
    by_rg = defaultdict(list)
    for row in sorted(rows):
        by_rg[bisect.bisect_right(starts, row) - 1].append(row)
    for rg, rrows in by_rg.items():
        rgm = md.row_group(rg)
        size = next(rgm.column(j).total_compressed_size
                    for j in range(rgm.num_columns)
                    if rgm.column(j).path_in_schema == "text")
        plan.append((shard, f, rg, starts[rg], rrows, size))

print(f"row groups to download: {len(plan)} | text data: "
      f"{sum(p[5] for p in plan) / 1e9:.2f} GB")
if input("Proceed? [y/N] ").strip().lower() != "y":
    raise SystemExit("aborted")

for n, (shard, f, rg, start, rows, _) in enumerate(plan, 1):
    with fs.open(f"datasets/{REPO}/{f}", "rb") as fh:
        t = pq.ParquetFile(fh).read_row_group(rg, columns=["id", "text"])
    ids, texts = t.column("id"), t.column("text")
    with open(OUT, "a") as out:
        for row in rows:
            k = row - start
            rec = {"shard": shard, "row": row,
                   "id": ids[k].as_py(), "text": texts[k].as_py()}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{n}/{len(plan)} row groups done", flush=True)

# sanity check: fetched text must line up with the metadata word counts
total = ok = 0
with open(OUT) as fh:
    for line in fh:
        d = json.loads(line)
        exp = wc.get((d["shard"], d["row"]))
        if exp is None:
            continue
        total += 1
        ok += abs(len(d["text"].split()) - exp) <= 0.05 * exp + 2
print(f"\nchecked {total} docs | word_count matches text within 5%: {ok / total:.1%}")
