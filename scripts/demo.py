"""Ask the running API one question and print a readable result.
Usage: python scripts/demo.py "your question"   (server: uvicorn uzlex.api:app --port 8000)"""
import json
import sys
import textwrap
import urllib.parse
import urllib.request

q = sys.argv[1]
url = "http://127.0.0.1:8000/answer?" + urllib.parse.urlencode({"q": q})
r = json.load(urllib.request.urlopen(url, timeout=90))

print("QUESTION:", q)
if r["mode"] == "answer":
    print(f"MODE: answer | STATUS: {r['status']} | model: {r['model']}")
    print("\nANSWER:")
    for para in r["answer"].split("\n"):
        print(textwrap.fill(para, 100) if para.strip() else "")
    print("\nSOURCES (number | year | script | cited | document):")
    for s in r["sources"]:
        label = f"{s['doc_type']} {s['title']}".strip()[:90]
        print(f"  [{s['n']}] {s['year']} | {s['script']} | {'cited' if s['cited'] else '-'} | {label}")
    if r["script_warning"]:
        print("\nWARNING: the answer mixes scripts inside a word")
else:
    print(f"MODE: retrieval only ({r['reason']})")
    print(r["message"])
    for d in r["results"]:
        label = f"{d['doc_type']} {d['title']}".strip()[:90]
        print(f"  {d['year']} | {d['script']} | {label}")
print("\n" + r["notice"])
