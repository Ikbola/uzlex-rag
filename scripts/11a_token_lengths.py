"""How many tokens do our chunks take in the XLM-R tokenizer?
Tells us how much a 128/256/512-token model would truncate."""
import pandas as pd
import numpy as np
from transformers import AutoTokenizer

df = pd.read_parquet("data/index_chunks.parquet")
print("columns:", list(df.columns))

text_col = next(c for c in ("text", "chunk_text", "chunk") if c in df.columns)
script_col = "doc_script" if "doc_script" in df.columns else ("script" if "script" in df.columns else None)

sample = df.sample(3000, random_state=0)
tok = AutoTokenizer.from_pretrained("xlm-roberta-base")

lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in sample[text_col]]
sample = sample.assign(ntok=lens)

def report(name, s):
    a = s.to_numpy()
    print(f"\n{name} (n={len(a)})")
    print("  tokens p10/p50/p90/max:", *[int(np.percentile(a, p)) for p in (10, 50, 90)], int(a.max()))
    for limit in (128, 256, 512):
        print(f"  longer than {limit}: {(a > limit).mean():.1%}")
    # fraction of the chunk a model with this window would actually see
    for limit in (128, 256, 512):
        print(f"  mean share of chunk seen at {limit}: {np.minimum(a, limit).sum() / a.sum():.1%}")

report("all chunks", sample["ntok"])
if script_col:
    for s, g in sample.groupby(script_col):
        report(f"script={s}", g["ntok"])
words = sample[text_col].str.split().str.len()
print(f"\nmean tokens per word: {sample['ntok'].sum() / words.sum():.2f}")
