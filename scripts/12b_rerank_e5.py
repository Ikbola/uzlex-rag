"""Rerank BM25(prefix7) top-50 with multilingual-e5-base: raw vs normalized text, dense vs hybrid (RRF)."""
import numpy as np, torch
from sentence_transformers import SentenceTransformer
from uzlex.bm25 import make_search
from uzlex.normalize import retrieval_key
from uzlex.evalutil import load_eval, texts, evaluate

TOPN, RRF_K = 50, 60
q, _ = load_eval()
bm25 = make_search(P=7)
cands = {r.question: bm25(r.question, TOPN) for r in q.itertuples()}
T = texts()
uniq = sorted({k for v in cands.values() for k in v})
print("questions:", len(cands), "| unique candidate chunks:", len(uniq))

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)
model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
model.max_seq_length = 512


def run(variant, f):
    docs = ["passage: " + f(T[k]) for k in uniq]
    E = model.encode(docs, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    emb = dict(zip(uniq, E))
    dense, hybrid = {}, {}
    for question, c in cands.items():
        qe = model.encode("query: " + f(question), normalize_embeddings=True)
        sc = np.array([emb[k] @ qe for k in c])
        order = np.argsort(-sc)
        dense[question] = [c[i] for i in order]
        drank = {c[i]: r for r, i in enumerate(order, 1)}
        fused = {k: 1 / (RRF_K + br) + 1 / (RRF_K + drank[k]) for br, k in enumerate(c, 1)}
        hybrid[question] = sorted(c, key=lambda k: -fused[k])
    evaluate(lambda qq, n: dense[qq], f"e5base_{variant}_dense")
    evaluate(lambda qq, n: hybrid[qq], f"e5base_{variant}_hybrid")


run("raw", lambda s: s)
run("norm", retrieval_key)
evaluate(lambda qq, n: cands[qq], "bm25_prefix7_top50")  # sanity: same candidate pool, BM25 order
