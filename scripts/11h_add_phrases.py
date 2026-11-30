import pandas as pd
from uzlex.evalutil import texts, norm

q = pd.read_csv("results/eval_questions.csv")
if "answer_phrase" in q.columns:
    q = q.drop(columns=["answer_phrase"])
ph = dict(pd.read_csv("results/answer_phrases.csv").values)
T = texts()
phrases, bad = [], 0
for r in q.itertuples():
    cid = f"{r.gold_shard}:{r.gold_row}:{r.gold_chunk}"
    p = ph.get(cid)
    n = norm(T[(r.gold_shard, r.gold_row, r.gold_chunk)])
    ok = isinstance(p, str) and any(norm(x) in n for x in p.split("|"))
    if not ok:
        bad += 1
        print("PHRASE NOT FOUND IN GOLD CHUNK:", cid, "->", p)
    phrases.append(p)
q["answer_phrase"] = phrases
print("questions:", len(q), "| phrases failing validation:", bad)
if bad == 0:
    q.to_csv("results/eval_questions.csv", index=False)
    print("wrote results/eval_questions.csv")
