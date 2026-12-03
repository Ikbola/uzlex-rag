import time
from uzlex.retriever import Retriever
from uzlex.evalutil import load_eval, evaluate

R = Retriever()

# 1) sanity: must reproduce the e5base_norm_hybrid numbers from Step 12b
evaluate(lambda qq, n: [x["key"] for x in R.search(qq, k=n)], "retriever_check", n=50)

# 2) what a user would see: one question per bucket, top 3 cards
q, _ = load_eval()
for b in ("A", "B", "C"):
    question = q[q.bucket == b].question.iloc[0]
    t0 = time.time()
    res = R.search(question, k=3)
    print(f"\n[{b}] {question}   ({time.time() - t0:.1f}s)")
    for i, x in enumerate(res, 1):
        print(f" {i}. doc {x['doc']} chunk {x['chunk'] + 1}/{x['n_chunks']} | {x['year'] or 'year unknown'} | {x['script']}")
        print(f"    {x['title']}")
        print(f"    {x['snippet'][:160]!r}")
