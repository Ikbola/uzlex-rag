"""Word-level BM25 over the normalized 'retrieval key' (both scripts -> one Latin form)."""
import os, pickle
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from uzlex.normalize import tokens
from uzlex.evalutil import evaluate

K1, B = 1.2, 0.75
idx = pd.read_parquet("data/index_chunks.parquet", columns=["shard", "row", "chunk_idx", "text"])
ids = list(zip(idx.shard.tolist(), idx.row.tolist(), idx.chunk_idx.tolist()))

if os.path.exists("data/bm25_word.npz"):
    W = sp.load_npz("data/bm25_word.npz")
    vocab = pickle.load(open("data/bm25_word_vocab.pkl", "rb"))
else:
    print("tokenizing 350k chunks (a few minutes)...")
    cv = CountVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None, dtype=np.float32)
    X = cv.fit_transform(idx.text).tocsr()
    N, V = X.shape
    df_ = np.bincount(X.indices, minlength=V)
    idf = np.log(1 + (N - df_ + 0.5) / (df_ + 0.5)).astype(np.float32)
    dl = np.asarray(X.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(N), np.diff(X.indptr))
    tf = X.data
    X.data = (tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl[rows] / dl.mean())) * idf[X.indices]).astype(np.float32)
    W = X.tocsc()
    vocab = cv.vocabulary_
    sp.save_npz("data/bm25_word.npz", W)
    pickle.dump(vocab, open("data/bm25_word_vocab.pkl", "wb"))
print("matrix:", W.shape, "nnz", W.nnz)

def search(question, n=100):
    term_ids = [vocab[t] for t in set(tokens(question)) if t in vocab]
    if not term_ids:
        return []
    scores = np.asarray(W[:, term_ids].sum(axis=1)).ravel()
    top = np.argpartition(-scores, n)[:n]
    top = top[np.argsort(-scores[top])]
    return [ids[i] for i in top]

evaluate(search, "bm25_word")
