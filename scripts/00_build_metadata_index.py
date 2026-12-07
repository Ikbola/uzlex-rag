# Copied unchanged from the uzcorpus-audit project (scripts/03_build_metadata_index.py).
"""Read ONLY metadata columns from every shard (no text) and save one index."""
import os
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

REPO = "Digitaluz/uzbek-language-corpus"
COLS = ["source", "domain", "register", "script",
        "format_origin", "publication_year", "word_count"]

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

files = sorted(
    f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
    if f.endswith(".parquet")
)
print("shards:", len(files))
with open("results/shard_files.txt", "w") as fh:
    fh.write("\n".join(files))

fs = HfFileSystem()
tables = []
for i, f in enumerate(files):
    with fs.open(f"datasets/{REPO}/{f}", "rb") as fh:
        t = pq.read_table(fh, columns=COLS)
    t = t.append_column("shard", pa.array([i] * t.num_rows, pa.int16()))
    t = t.append_column("row", pa.array(range(t.num_rows), pa.int32()))
    tables.append(t)
    print(f"{i:3d} {f} rows={t.num_rows}", flush=True)

meta = pa.concat_tables(tables)
pq.write_table(meta, "data/metadata.parquet")

df = meta.select(["source", "script", "format_origin", "word_count"]).to_pandas()
print("\ntotal docs:", len(df), "| total words:", int(df.word_count.sum()))
print("\nsource share of WORDS (card: NatLib 30.1, Tahrirchi 21.1, Web 16.6, ...):")
print((df.groupby("source").word_count.sum() / df.word_count.sum() * 100).round(1)
      .sort_values(ascending=False))
print("\nscript share of DOCS (card: ~52% Latin, 46% Cyrillic, 2% Mixed):")
print((df.script.value_counts(normalize=True) * 100).round(1))
print("\nformat_origin docs:")
print(df.format_origin.value_counts())
