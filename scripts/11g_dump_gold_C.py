import pandas as pd

q = pd.read_csv("results/eval_questions.csv")
q = q[q.bucket == "C"]
idx = pd.read_parquet("data/index_chunks.parquet", columns=["shard", "row", "chunk_idx", "text"])
m = q.merge(idx, left_on=["gold_shard", "gold_row", "gold_chunk"],
            right_on=["shard", "row", "chunk_idx"], how="left")
with open("data/gold_C.txt", "w", encoding="utf-8") as f:
    for r in m.itertuples():
        f.write(f"=== C | {r.gold_shard}:{r.gold_row}:{r.gold_chunk}\nQ: {r.question}\n{r.text}\n\n")
print("wrote", len(m), "chunks; missing text:", int(m.text.isna().sum()))
