import sys, json, urllib.parse, urllib.request

q = " ".join(sys.argv[1:])
url = "http://127.0.0.1:8000/search?" + urllib.parse.urlencode({"q": q, "k": 5})
d = json.load(urllib.request.urlopen(url))
print("Q:", d["query"])
for i, r in enumerate(d["results"], 1):
    print(f"{i}. [{r['doc']}] {r['year'] or 'year unknown'} | {r['script']} | {r['doc_type']} | {r['title']}")
    print(f"   chunks {r['matching_chunks']} of {r['n_chunks']} | copies {r['also_in']} | repeal_stub={r['repeal_stub']}")
    print("   ", r["snippet"][:200].replace("\n", " "))
