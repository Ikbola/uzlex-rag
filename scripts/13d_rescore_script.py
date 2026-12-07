"""Stricter script check on saved answers: any word in the other script, not only words mixing both.
Reads results/answers_eval.csv; makes no API calls."""
import re
import pandas as pd

CYR, LAT = "[\u0400-\u04FF]", "[A-Za-z]"


def words_with(text, pat):
    return [w for w in re.findall(r"\w+", text) if re.search(pat, w)]


d = pd.read_csv("results/answers_eval.csv")
flagged, total = [], 0
for r in d.itertuples():
    if not isinstance(r.answer, str) or r.status == "UNPARSED":
        continue
    total += 1
    q_cyr = len(re.findall(CYR, r.question)) > len(re.findall(LAT, r.question))
    foreign = words_with(r.answer, LAT) if q_cyr else words_with(r.answer, CYR)
    if foreign:
        flagged.append((r.kind, r.bucket, r.status, "Cyrillic" if q_cyr else "Latin", foreign))
print(f"answers checked: {total} | with at least one word in the other script: {len(flagged)}")
for kind, bucket, status, script, foreign in flagged:
    print(f"  {kind}/{bucket} {status} ({script} question): {sorted(set(foreign))[:12]}")
