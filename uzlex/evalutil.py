import functools
import pandas as pd
from uzlex.normalize import tokens


@functools.lru_cache(maxsize=1)
def texts():
    idx = pd.read_parquet("data/index_chunks.parquet",
                          columns=["shard", "row", "chunk_idx", "text"])
    return {(s, r, c): t for s, r, c, t in idx.itertuples(index=False)}


def norm(text):
    return " " + " ".join(tokens(text)) + " "


def has_answer(chunk_text, phrase):
    n = norm(chunk_text)
    return any(norm(p) in n for p in phrase.split("|") if p.strip())


def load_eval():
    q = pd.read_csv("results/eval_questions.csv")
    keys = pd.read_parquet("data/doc_keys.parquet", columns=["shard", "row", "key"])
    kmap = {(s, r): k for s, r, k in keys.itertuples(index=False)}
    q["gold_key"] = [kmap[(s, r)] for s, r in zip(q.gold_shard, q.gold_row)]
    return q, kmap


def _report(df, col, title):
    print(f"\n--- {title} ---")
    for b, g in list(df.groupby("bucket")) + [("ALL", df)]:
        rk = g[col]
        cells = [f"hit@{k} {int((rk <= k).sum())}/{len(g)}" for k in (1, 5, 10)]
        print(f"  {b:>3}: " + "  ".join(cells) + f"  MRR {(1 / rk).fillna(0).mean():.2f}")


def evaluate(search, name, n=100):
    """search(question, n) -> list of (shard, row, chunk_idx), best first."""
    q, kmap = load_eval()
    T = texts() if "answer_phrase" in q.columns else None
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
        ans_rank = None
        if T is not None and isinstance(r.answer_phrase, str):
            for pos, key in enumerate(ranked, 1):
                if has_answer(T[key], r.answer_phrase):
                    ans_rank = pos
                    break
        out.append(dict(bucket=r.bucket, question=r.question,
                        group_rank=g, exact_chunk_rank=chunk_rank, answer_rank=ans_rank))
    df = pd.DataFrame(out)
    df.to_csv(f"results/baseline_{name}.csv", index=False)
    print(f"\n=== {name} ===")
    _report(df, "group_rank", "strict: same document group (deduped)")
    if T is not None:
        _report(df, "answer_rank", "answer-based: chunk contains the answer phrase (raw chunk rank)")
    return df
