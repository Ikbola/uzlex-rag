import pickle
import numpy as np, pandas as pd, scipy.sparse as sp
from uzlex.normalize import tokens

K1, B = 1.2, 0.75


def _collapse(X, vocab, P):
    if P is None:
        return X, vocab
    stems, r, c = {}, [], []
    for w, i in vocab.items():
        r.append(i)
        c.append(stems.setdefault(w[:P], len(stems)))
    M = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(X.shape[1], len(stems)))
    return (X @ M).tocsr(), stems


def _bm25(X):
    X = X.copy()
    N, V = X.shape
    df_ = np.bincount(X.indices, minlength=V)
    idf = np.log(1 + (N - df_ + 0.5) / (df_ + 0.5)).astype(np.float32)
    dl = np.asarray(X.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(N), np.diff(X.indptr))
    tf = X.data
    X.data = (tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl[rows] / dl.mean())) * idf[X.indices]).astype(np.float32)
    return X.tocsc()


def make_search(P=None):
    """Word-level BM25 over the normalized key; P = prefix-stem length (None = off)."""
    idx = pd.read_parquet("data/index_chunks.parquet", columns=["shard", "row", "chunk_idx"])
    ids = list(zip(idx.shard.tolist(), idx.row.tolist(), idx.chunk_idx.tolist()))
    X = sp.load_npz("data/counts_word.npz").tocsr()
    vocab = pickle.load(open("data/counts_word_vocab.pkl", "rb"))
    Xp, vp = _collapse(X, vocab, P)
    W = _bm25(Xp)

    def search(question, n=100):
        terms = {t[:P] if P else t for t in tokens(question)}
        term_ids = [vp[t] for t in terms if t in vp]
        if not term_ids:
            return []
        scores = np.asarray(W[:, term_ids].sum(axis=1)).ravel()
        top = np.argpartition(-scores, n)[:n]
        top = top[np.argsort(-scores[top])]
        return [ids[i] for i in top]

    return search
