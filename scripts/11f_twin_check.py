import pickle
import numpy as np, pandas as pd, scipy.sparse as sp
from uzlex.normalize import tokens
from uzlex.evalutil import load_eval

idx = pd.read_parquet("data/index_chunks.parquet", columns=["shard", "row", "chunk_idx", "text"])
ids = list(zip(idx.shard.tolist(), idx.row.tolist(), idx.chunk_idx.tolist()))
pos = {k: i for i, k in enumerate(ids)}
W = sp.load_npz("data/bm25_word.npz")
vocab = pickle.load(open("data/bm25_word_vocab.pkl", "rb"))
q, kmap = load_eval()
res = pd.read_csv("results/baseline_bm25_word.csv")

for r, s in zip(q.itertuples(), res.itertuples()):
    if s.group_rank == 1:
        continue
    gi = pos[(r.gold_shard, r.gold_row, r.gold_chunk)]
    gset = set(tokens(idx.text.iloc[gi]))
    term_ids = [vocab[t] for t in set(tokens(r.question)) if t in vocab]
    scores = np.asarray(W[:, term_ids].sum(axis=1)).ravel()
    top = np.argpartition(-scores, 5)[:5]
    top = top[np.argsort(-scores[top])]
    print(f"\n[{r.bucket}] gold=({r.gold_shard},{r.gold_row},{r.gold_chunk}) group_rank={s.group_rank}")
    print("Q:", r.question[:100])
    for rank, i in enumerate(top, 1):
        t = set(tokens(idx.text.iloc[i]))
        jac = len(gset & t) / len(gset | t)
        same = kmap.get((ids[i][0], ids[i][1])) == r.gold_key
        print(f"  top{rank}: jaccard={jac:.2f} same_group={same} doc=({ids[i][0]},{ids[i][1]}) chunk={ids[i][2]}")
