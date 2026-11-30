import pandas as pd

def load_eval():
    q = pd.read_csv("results/eval_questions.csv")
    keys = pd.read_parquet("data/doc_keys.parquet", columns=["shard", "row", "key"])
    kmap = {(s, r): k for s, r, k in keys.itertuples(index=False)}
    q["gold_key"] = [kmap[(s, r)] for s, r in zip(q.gold_shard, q.gold_row)]
    return q, kmap

def evaluate(search, name, n=100):
    """search(question, n) -> list of (shard, row, chunk_idx), best first."""
    q, kmap = load_eval()
    out = []
    for r in q.itertuples():
        ranked = search(r.question, n)
        gold_chunk = (r.gold_shard, r.gold_row, r.gold_chunk)
        groups, chunk_rank = [], None
        for pos, (s, rw, c) in enumerate(ranked, 1):
            if chunk_rank is None and (s, rw, c) == gold_chunk:
                chunk_rank = pos
            k = kmap.get((s, rw))
            if k not in groups:
                groups.append(k)
        g = groups.index(r.gold_key) + 1 if r.gold_key in groups else None
        out.append(dict(bucket=r.bucket, question=r.question,
                        group_rank=g, exact_chunk_rank=chunk_rank))
    df = pd.DataFrame(out)
    df.to_csv(f"results/baseline_{name}.csv", index=False)

    print(f"\n=== {name} ===  (document-group rank; 100 chunks searched)")
    for b, g in list(df.groupby("bucket")) + [("ALL", df)]:
        rk = g["group_rank"]
        cells = [f"hit@{k} {int((rk <= k).sum())}/{len(g)}" for k in (1, 5, 10)]
        mrr = (1 / rk).fillna(0).mean()
        print(f"  {b:>3}: " + "  ".join(cells) + f"  MRR {mrr:.2f}")
    return df
