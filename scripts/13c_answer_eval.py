"""Answer-quality check on a sample. Usage: python scripts/13c_answer_eval.py [questions_per_bucket]"""
import re, sys
import pandas as pd
from uzlex.answer import Answerer
from uzlex.evalutil import load_eval, has_answer

PER_BUCKET = int(sys.argv[1]) if len(sys.argv) > 1 else 4
CONTROLS = [  # the corpus cannot answer these; the right behavior is NOT_FOUND
    "O'zbekistonning eng baland cho'qqisi qaysi?",
    "Bitkoin bilan soliq to'lash 2030-yilda qanday bo'ladi?",
    "Toshkent metrosida bir martalik chipta narxi qancha?",
    "Marsda yer uchastkasiga mulk huquqi qanday rasmiylashtiriladi?",
    "Ўзбекистонда энг баланд чўққи қайси?",
]


def script_of(text):
    cyr = len(re.findall("[\u0400-\u04FF]", text))
    lat = len(re.findall("[A-Za-z]", text))
    return "Cyrillic" if cyr > lat else "Latin"


q, _ = load_eval()
rows = [("eval", r.bucket, r.question, r.answer_phrase)
        for b in "ABC" for r in q[q.bucket == b].head(PER_BUCKET).itertuples()]
rows += [("control", "ctrl", c, None) for c in CONTROLS]

A = Answerer()
out = []
for i, (kind, bucket, question, phrase) in enumerate(rows, 1):
    print(f"[{i}/{len(rows)}] {bucket}: {question[:70]}", flush=True)
    try:
        r = A.answer(question)
    except Exception as e:
        print("  FAILED:", str(e)[:150], flush=True)
        continue
    all_txt = [s["text"] for s in r["sources"]]
    cited_txt = [s["text"] for s in r["sources"] if s["n"] in r["cited"]]
    out.append(dict(
        kind=kind, bucket=bucket, question=question, status=r["status"], model=r["model"],
        cited=str(r["cited"]), has_citation=bool(r["cited"]), invalid_cites=len(r["invalid_citations"]),
        mixed_words=r["mixed_script_words"], retried=r["retried"], script_warning=r["script_warning"],
        script_ok=script_of(question) == script_of(r["answer"]),
        phrase_in_sources=None if phrase is None else any(has_answer(t, phrase) for t in all_txt),
        phrase_in_cited=None if phrase is None else any(has_answer(t, phrase) for t in cited_txt),
        answer=r["answer"]))
    pd.DataFrame(out).to_csv("results/answers_eval.csv", index=False)

df = pd.DataFrame(out)
if df.empty:
    sys.exit("nothing finished - rerun later (answers already finished are cached)")
ev, ct = df[df.kind == "eval"], df[df.kind == "control"]
ans = ev[ev.status == "ANSWERED"]
print("\n" + "=" * 70)
print("models used:", df.model.value_counts().to_dict())
print(f"eval questions finished: {len(ev)} of {PER_BUCKET * 3} | answered {len(ans)} | "
      f"not_found {int((ev.status == 'NOT_FOUND').sum())} | unparsed {int((ev.status == 'UNPARSED').sum())}")
print(f"  sources given to the model contain the answer phrase: {int(ev.phrase_in_sources.astype(bool).sum())}/{len(ev)}")
print(f"  answered AND a cited chunk contains the phrase: {int(ans.phrase_in_cited.astype(bool).sum())}/{len(ans)}")
print(f"  answered although NO source contains the phrase: {int((~ans.phrase_in_sources.astype(bool)).sum())}")
print(f"  answers with a citation: {int(ans.has_citation.sum())}/{len(ans)} | invalid citation numbers: {int(ans.invalid_cites.sum())}")
print(f"  answer script matches question script: {int(ev.script_ok.sum())}/{len(ev)} | answers with mixed-script words: {int((ev.mixed_words > 0).sum())}")
print(f"controls: NOT_FOUND {int((ct.status == 'NOT_FOUND').sum())}/{len(ct)} | "
      f"wrongly answered: {ct[ct.status == 'ANSWERED'].question.tolist()}")
