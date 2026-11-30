import pickle
import numpy as np, pandas as pd, scipy.sparse as sp
from uzlex.normalize import tokens
from uzlex.evalutil import load_eval

idx = pd.read_parquet("data/index_chunks.parquet", columns=["shard", "row", "chunk_idx", "text"])
ids = list(zip(idx.shard.tolist(), idx.row.tolist(), idx.chunk_idx.tolist()))
pos = {k: i for i, k in enumerate(ids)}
W = sp.load_npz("data/bm25_word.npz")
vocab = pickle.load(open("data/bm25_word_vocab.pkl", "rb"))

q, _ = load_eval()
res = pd.read_csv("results/baseline_bm25_word.csv")

for i, (r, s) in enumerate(zip(q.itertuples(), res.itertuples())):
    if s.group_rank == 1:
        continue
    qt = sorted(set(tokens(r.question)))
    gi = pos[(r.gold_shard, r.gold_row, r.gold_chunk)]
    gold_toks = set(tokens(idx.text.iloc[gi]))
    missing = [t for t in qt if t not in gold_toks]
    oov = [t for t in qt if t not in vocab]
    term_ids = [vocab[t] for t in qt if t in vocab]
    scores = np.asarray(W[:, term_ids].sum(axis=1)).ravel()
    top = int(scores.argmax())
    print(f"\n[{r.bucket}] rank={s.group_rank}  exact_chunk_rank={s.exact_chunk_rank}")
    print("Q:", r.question)
    print("query terms:", qt)
    print("NOT in gold chunk:", missing)
    print("NOT in vocabulary at all:", oov)
    print("TOP-1:", idx.text.iloc[top][:220].replace("\n", " "))
    print("GOLD :", idx.text.iloc[gi][:220].replace("\n", " "))
