"""Build README tables from results/baseline_*.csv (no numbers typed by hand)."""
import pandas as pd

MAIN = [("bm25_word_recheck", "BM25, whole words"),
        ("bm25_prefix7", "BM25, 7-letter prefixes"),
        ("e5base_raw_dense", "e5-base dense, raw text"),
        ("e5base_norm_dense", "e5-base dense, normalized text"),
        ("e5base_raw_hybrid", "BM25 top-50 + e5 (raw) via RRF"),
        ("e5base_norm_hybrid", "BM25 top-50 + e5 (normalized) via RRF  <- final")]
PREFIX = [("bm25_word_recheck", "whole words"), ("bm25_prefix4", "4"), ("bm25_prefix5", "5"),
          ("bm25_prefix6", "6"), ("bm25_prefix7", "7")]


def load(name):
    return pd.read_csv(f"results/baseline_{name}.csv")


def count(d, col, k):
    return int((pd.to_numeric(d[col], errors="coerce").fillna(10**9) <= k).sum())


def table(runs, header, cols):
    out = ["| " + " | ".join([header] + [c[0] for c in cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, label in runs:
        d = load(name)
        out.append("| " + " | ".join([label] + [str(count(d, c, k)) for _, c, k in cols]) + " |")
    return "\n".join(out)


main_cols = [("answer@1", "answer_rank", 1), ("answer@5", "answer_rank", 5), ("answer@10", "answer_rank", 10),
             ("strict@10", "group_rank", 10)]
parts = ["### Retrieval (36 questions; count of questions answered within the top k)\n",
         table(MAIN, "method", main_cols), "\n### Prefix length (BM25 only)\n",
         table(PREFIX, "prefix length", main_cols)]

d0 = load("e5base_norm_hybrid")
if "bucket" in d0.columns:
    parts.append("\n### By bucket (answer-based, 12 questions each): @1 / @10\n")
    buckets = sorted(d0.bucket.unique())
    parts.append("| method | " + " | ".join(f"bucket {b}" for b in buckets) + " |")
    parts.append("|" + "---|" * (len(buckets) + 1))
    for name, label in MAIN:
        d = load(name)
        cells = []
        for b in buckets:
            s = d[d.bucket == b]
            cells.append(f"{count(s, 'answer_rank', 1)} / {count(s, 'answer_rank', 10)}")
        parts.append("| " + " | ".join([label] + cells) + " |")
else:
    parts.append("\n(no 'bucket' column in the baseline CSVs; by-bucket table skipped)")

text = "\n".join(parts) + "\n"
open("results/retrieval_tables.md", "w").write(text)
print(text)
