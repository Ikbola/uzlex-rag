"""Word-level BM25 with prefix-truncation stemming; compares P = none,4,5,6,7."""
import os, pickle
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from uzlex.normalize import tokens
from uzlex.evalutil import evaluate

K1, B = 1.2, 0.75
idx = pd.read_parquet("data/index_chunks.parquet", columns=["shard", "row", "chunk_idx", "text"])
ids = list(zip(idx.shard.tolist(), idx.row.tolist(), idx.chunk_idx.tolist()))

if os.path.exists("data/counts_word.npz"):
    X = sp.load_npz("data/counts_word.npz").tocsr()
    vocab = pickle.load(open("data/counts_word_vocab.pkl", "rb"))
else:
    print("tokenizing 350k chunks (a few minutes)...")
    cv = CountVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None, dtype=np.float32)
    X = cv.fit_transform(idx.text).tocsr()
    vocab = cv.vocabulary_
    sp.save_npz("data/counts_word.npz", X)
    pickle.dump(vocab, open("data/counts_word_vocab.pkl", "wb"))

def collapse(X, vocab, P):
    if P is None:
        return X, vocab
    stems, r, c = {}, [], []
    for w, i in vocab.items():
        r.append(i); c.append(stems.setdefault(w[:P], len(stems)))
    M = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(X.shape[1], len(stems)))
    return (X @ M).tocsr(), stems

def bm25(X):
    X = X.copy()
    N, V = X.shape
    df_ = np.bincount(X.indices, minlength=V)
    idf = np.log(1 + (N - df_ + 0.5) / (df_ + 0.5)).astype(np.float32)
    dl = np.asarray(X.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(N), np.diff(X.indptr))
    tf = X.data
    X.data = (tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl[rows] / dl.mean())) * idf[X.indices]).astype(np.float32)
    return X.tocsc()

for P in (None, 4, 5, 6, 7):
    Xp, vp = collapse(X, vocab, P)
    W = bm25(Xp)

    def search(question, n=100, W=W, vp=vp, P=P):
        terms = {t[:P] if P else t for t in tokens(question)}
        term_ids = [vp[t] for t in terms if t in vp]
        if not term_ids:
            return []
        scores = np.asarray(W[:, term_ids].sum(axis=1)).ravel()
        top = np.argpartition(-scores, n)[:n]
        top = top[np.argsort(-scores[top])]
        return [ids[i] for i in top]

    evaluate(search, f"bm25_prefix{P}" if P else "bm25_word_recheck")
