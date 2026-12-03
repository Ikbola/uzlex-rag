import os, pickle
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer
from uzlex.bm25 import make_search
from uzlex.normalize import retrieval_key
from uzlex.evalutil import texts

CACHE = "data/emb_cache_e5_norm.pkl"


class Retriever:
    """BM25 (prefix-7 stems) top-N -> e5-base on normalized text -> RRF fusion."""

    def __init__(self, topn=50, rrf_k=60, P=7):
        self.topn, self.rrf_k = topn, rrf_k
        self.bm25 = make_search(P)
        self.T = texts()
        self.meta = pd.read_parquet(
            "data/index_chunks.parquet",
            columns=["shard", "row", "chunk_idx", "n_chunks", "year", "script",
                     "domain", "repeal_stub", "lexuz_comment"],
        ).set_index(["shard", "row", "chunk_idx"])
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
        self.model.max_seq_length = 512
        self.emb = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}

    def _embed_missing(self, keys):
        missing = [k for k in keys if k not in self.emb]
        if not missing:
            return
        docs = ["passage: " + retrieval_key(self.T[k]) for k in missing]
        E = self.model.encode(docs, batch_size=16, normalize_embeddings=True)
        self.emb.update(zip(missing, E))
        pickle.dump(self.emb, open(CACHE, "wb"))

    def _card(self, key, score):
        s, r, c = key
        m = self.meta.loc[key]
        text = self.T[key]
        opening = self.T.get((s, r, 0), text).split()[:40]
        year = None if pd.isna(m.year) else int(m.year)
        return dict(key=key, doc=f"{s}:{r}", chunk=int(c), n_chunks=int(m.n_chunks),
                    title=" ".join(opening), year=year, script=m.script,
                    repeal_stub=bool(m.repeal_stub), lexuz_comment=bool(m.lexuz_comment),
                    score=float(score), snippet=text[:400])

    def search(self, question, k=5):
        cands = self.bm25(question, self.topn)
        if not cands:
            return []
        self._embed_missing(cands)
        qe = self.model.encode("query: " + retrieval_key(question), normalize_embeddings=True)
        sc = np.array([self.emb[c] @ qe for c in cands])
        order = np.argsort(-sc)
        drank = {cands[i]: rk for rk, i in enumerate(order, 1)}
        fused = {c: 1 / (self.rrf_k + b) + 1 / (self.rrf_k + drank[c]) for b, c in enumerate(cands, 1)}
        top = sorted(cands, key=lambda c: -fused[c])[:k]
        return [self._card(c, fused[c]) for c in top]
