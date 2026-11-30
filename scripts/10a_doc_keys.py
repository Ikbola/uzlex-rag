"""Title key per doc (first 25 normalized tokens) -> which docs share a title across scripts."""
import hashlib
import json

import pandas as pd

from uzlex.normalize import tokens

feat = pd.read_parquet("data/lex_features.parquet", columns=["shard", "row", "id", "script"])
info = {(int(s), int(r)): (i, sc) for s, r, i, sc in zip(feat.shard, feat.row, feat.id, feat.script)}
rows = []
with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        i, sc = info[(d["shard"], d["row"])]
        key = " ".join(tokens(" ".join(d["text"].split()[:40]))[:25])
        rows.append((d["shard"], d["row"], i, sc, hashlib.md5(key.encode()).hexdigest()))
df = pd.DataFrame(rows, columns=["shard", "row", "id", "script", "key"])
df["group_size"] = df.groupby("key").id.transform("size")
df["group_has_latin"] = df.script.eq("Latin").groupby(df.key).transform("any")
df.to_parquet("data/doc_keys.parquet")
cyr = df[df.script == "Cyrillic"]
print("docs:", len(df), "| groups:", df.key.nunique())
print("Cyrillic docs with no Latin doc in their title group:", int((~cyr.group_has_latin).sum()),
      f"({(~cyr.group_has_latin).mean():.1%} of Cyrillic)")
print("docs in groups of size >1:", int((df.group_size > 1).sum()))
