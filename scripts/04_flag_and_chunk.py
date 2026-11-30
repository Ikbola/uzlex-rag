"""Flag repeal stubs / boilerplate (stats), then chunk all docs to data/chunks.parquet."""
import json
import random
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

WIN, STRIDE, MIN_TAIL = 200, 160, 50
REPEAL = re.compile(r"(kuchini\s+yo.qotgan\s+deb\s+topish|кучини\s+йўқотган\s+деб\s+топиш)", re.I)
LEX = re.compile(r"LexUZ", re.I)
PH = re.compile(r"\[(IP_ADDRESS|BIRTH_DATE)\]")

cat = ["source", "domain", "script"]
m = pq.read_table("data/metadata.parquet",
                  columns=cat + ["word_count", "publication_year", "shard", "row"],
                  read_dictionary=cat).to_pandas()
m = m[(m.source == "Lex.uz") & (m.word_count >= 30)]
meta = {(int(s), int(r)): (str(d), str(sc), float(y))
        for s, r, d, sc, y in zip(m.shard, m.row, m.domain, m.script, m.publication_year)}


def windows(words):
    n = len(words)
    if n <= WIN + MIN_TAIL:
        yield 0, words
        return
    start = 0
    while True:
        if start + WIN >= n:
            start = max(0, n - WIN)
            yield start, words[start:n]
            break
        yield start, words[start:start + WIN]
        start += STRIDE


schema = pa.schema([
    ("shard", pa.int16()), ("row", pa.int32()), ("id", pa.string()),
    ("chunk_idx", pa.int16()), ("n_chunks", pa.int16()), ("start_word", pa.int32()),
    ("n_words", pa.int32()), ("text", pa.string()),
    ("year", pa.float32()), ("script", pa.string()), ("domain", pa.string()),
    ("repeal_stub", pa.bool_()), ("lexuz_comment", pa.bool_()),
])
writer = pq.ParquetWriter("data/chunks.parquet", schema)
batch, doc_rows = [], []
lex_ctx, ph_ctx = [], {"IP_ADDRESS": [], "BIRTH_DATE": []}


def flush():
    global batch
    if batch:
        writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        batch = []


with open("data/lex_texts.jsonl") as fh:
    for line in fh:
        d = json.loads(line)
        t = d["text"]
        dom, sc, yr = meta[(d["shard"], d["row"])]
        words = t.split()
        repeal = bool(REPEAL.search(t[:600]))
        lex = LEX.search(t)
        if lex and len(lex_ctx) < 200:
            lex_ctx.append(t[max(0, lex.start() - 80): lex.end() + 80].replace("\n", " "))
        for p in PH.finditer(t):
            if len(ph_ctx[p.group(1)]) < 200:
                ph_ctx[p.group(1)].append(t[max(0, p.start() - 60): p.end() + 60].replace("\n", " "))
        doc_rows.append({"words": len(words), "script": sc, "repeal": repeal, "lex": bool(lex)})
        wins = list(windows(words))
        for i, (start, w) in enumerate(wins):
            batch.append({"shard": d["shard"], "row": d["row"], "id": d["id"],
                          "chunk_idx": i, "n_chunks": len(wins), "start_word": start,
                          "n_words": len(w), "text": " ".join(w), "year": yr,
                          "script": sc, "domain": dom,
                          "repeal_stub": repeal, "lexuz_comment": bool(lex)})
        if len(batch) >= 20000:
            flush()
flush()
writer.close()

docs = pd.DataFrame(doc_rows)
print("docs:", len(docs))
print(f"\nrepeal-style notice in first 600 chars: {docs.repeal.mean():.1%}")
docs["len_bucket"] = pd.cut(docs.words, [0, 100, 300, 1000, 10**9],
                            labels=["<100", "100-300", "300-1000", ">1000"])
print("\nrepeal share by length bucket:")
print(docs.groupby("len_bucket", observed=True).repeal.agg(["mean", "size"]).round(3))
print("\nrepeal share by script:")
print(docs.groupby("script").repeal.mean().round(3))
print(f"\ndocs containing 'LexUZ': {docs.lex.mean():.1%}")

rng = random.Random(5)
print("\n--- 'LexUZ' contexts ---")
for c in rng.sample(lex_ctx, min(4, len(lex_ctx))):
    print("•", c)
for k in ["IP_ADDRESS", "BIRTH_DATE"]:
    print(f"\n--- [{k}] contexts ---")
    for c in rng.sample(ph_ctx[k], min(4, len(ph_ctx[k]))):
        print("•", c)

ch = pq.read_table("data/chunks.parquet", columns=["n_words", "n_chunks", "chunk_idx"]).to_pandas()
print("\ntotal chunks:", len(ch))
print("words per chunk percentiles:\n", ch.n_words.quantile([.1, .5, .9]).round(0))
print("chunks per doc (percentiles):\n",
      ch[ch.chunk_idx == 0].n_chunks.quantile([.5, .9, .99]).round(0))
print("max chunks in one doc:", int(ch.n_chunks.max()))
