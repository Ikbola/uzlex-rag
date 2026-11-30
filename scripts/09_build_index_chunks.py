"""Apply exclusion rules to chunks -> data/index_chunks.parquet (what we actually search)."""
import random
import re
from collections import Counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

fl = pd.read_parquet("data/doc_flags.parquet",
                     columns=["shard", "row", "id", "lost_force", "ru_text_note",
                              "cyr_dup", "twin_id"])
bad = dict(zip(fl.id, fl.lost_force | fl.ru_text_note))
excl, reason = set(), {}
for s, r, l, ru, cd, tw in zip(fl.shard, fl.row, fl.lost_force, fl.ru_text_note,
                               fl.cyr_dup, fl.twin_id):
    k = (int(s), int(r))
    if l or ru:
        excl.add(k)
        reason[k] = "lost_force" if l else "ru_text_note"
    elif cd and not bad.get(tw, False):
        excl.add(k)
        reason[k] = "cyr_duplicate"

NOTE = re.compile(r"LexUZ\s*(?:sharhi|шарҳи)", re.I)
AHAM = re.compile(r"(?:ahamiyatini|аҳамиятини)\s*(?:yo.qot|йўқот)", re.I)

pf = pq.ParquetFile("data/chunks.parquet")
writer, aham, stats, unk_heads = None, set(), Counter(), []
for b in pf.iter_batches(batch_size=20000):
    t = pa.Table.from_batches([b])
    keep = []
    for r in t.to_pandas().itertuples(index=False):
        k = (int(r.shard), int(r.row))
        if r.chunk_idx == 0:
            m = NOTE.search(r.text)
            if m and AHAM.search(r.text[m.start(): m.start() + 700]):
                aham.add(k)
            if pd.isna(r.year) and len(unk_heads) < 400:
                unk_heads.append(r.text[:250])
        if k in excl:
            stats["chunks dropped: " + reason[k]] += 1
            keep.append(False)
        elif k in aham:
            stats["chunks dropped: lost_significance"] += 1
            keep.append(False)
        elif "[BIRTH_DATE]" in r.text:
            stats["chunks dropped: BIRTH_DATE"] += 1
            keep.append(False)
        else:
            keep.append(True)
    out = t.filter(pa.array(keep))
    if writer is None:
        writer = pq.ParquetWriter("data/index_chunks.parquet", t.schema)
    writer.write_table(out)
    stats["chunks kept"] += sum(keep)
writer.close()

print("\n".join(f"{k}: {v}" for k, v in sorted(stats.items())))
print("lost_significance docs:", len(aham))
kept = pq.read_table("data/index_chunks.parquet",
                     columns=["shard", "row", "script", "n_words"]).to_pandas()
docs = kept.drop_duplicates(["shard", "row"])
print("\ndocs in index:", len(docs), "| chunks:", len(kept),
      "| words:", int(kept.n_words.sum()))
print("docs by script:\n", docs.script.value_counts().to_string())
print("\n--- 5 unknown-year documents (first 250 chars) ---")
for h in random.Random(5).sample(unk_heads, 5):
    print("•", h)
