import pandas as pd

idx = pd.read_parquet("data/index_chunks.parquet")
keys = pd.read_parquet("data/doc_keys.parquet")
q = pd.read_csv("results/eval_questions.csv")

print("index_chunks:", idx.shape, list(idx.columns))
print(idx.drop(columns=[c for c in idx.columns if c in ("text", "chunk_text")]).head(3).to_string())
print("\ndoc_keys:", keys.shape, list(keys.columns))
print(keys.head(3).to_string())
print("\neval_questions:", q.shape)
print(q["bucket"].value_counts().to_string())
print(q.head(2).to_string())
