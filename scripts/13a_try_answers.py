from uzlex.answer import Answerer
from uzlex.evalutil import load_eval

q, _ = load_eval()
questions = [q[q.bucket == b].question.iloc[i] for b in ("A", "B", "C") for i in (0, 1)]
controls = [
    "O'zbekistonning eng baland cho'qqisi qaysi?",
    "Bitkoin bilan soliq to'lash 2030-yilda qanday bo'ladi?",
]
A = Answerer()
for question in questions + controls:
    print("\n" + "=" * 80)
    print("Q:", question, flush=True)
    try:
        r = A.answer(question)
    except Exception as e:
        print("FAILED:", str(e)[:200])
        continue
    print("STATUS:", r["status"], "| model:", r["model"], "| cited:", r["cited"],
          "| invalid:", r["invalid_citations"], "| mixed-script words:", r["mixed_script_words"],
          "| tokens in/out:", r["tokens"])
    print(r["answer"])
    for s in r["sources"]:
        if s["n"] in r["cited"]:
            print(f"   [{s['n']}] doc {s['doc']} | {s['year'] or 'year unknown'} | {s['script']} | chunk {s['chunk'] + 1}/{s['n_chunks']}")
