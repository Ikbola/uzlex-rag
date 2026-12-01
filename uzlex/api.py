import re, threading
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, Query

NOTICE = ("Search over a fixed snapshot of Lex.uz texts, for research and learning. "
          "Not legal advice. A missing repeal flag does not mean a document is in force; "
          "partial repeals and later amendments are not tracked. Check lex.uz for the current text.")
BOILERPLATE = re.compile(r"(Норасмий таржима|Norasmiy tarjima|Олдинги таҳрирга қаранг\.?|Oldingi tahrirga qarang\.?)")
MARKERS = {"qarori", "farmoni", "farmoyishi", "qonuni", "buyrugʻi", "buyrug'i",
           "қарори", "фармони", "фармойиши", "қонуни", "буйруғи"}

state, lock = {}, threading.Lock()


@asynccontextmanager
async def lifespan(app):
    from uzlex.retriever import Retriever
    state["R"] = Retriever()
    keys = pd.read_parquet("data/doc_keys.parquet", columns=["shard", "row", "key"])
    state["key"] = {(s, r): k for s, r, k in keys.itertuples(index=False)}
    yield
    state.clear()


app = FastAPI(title="uzlex-rag retrieval", lifespan=lifespan)


def split_title(t, n=20):
    """'<issuer> <type-word> <subject...>' -> ('<issuer> <type-word>', '<subject first n words>')."""
    words = BOILERPLATE.sub("", t).split()
    for i, w in enumerate(words[:8]):
        if w.lower().strip(",.:") in MARKERS:
            return " ".join(words[:i + 1]), " ".join(words[i + 1:i + 1 + n])
    return "", " ".join(words[:n])


def group_by_document(cards):
    """cards are best-first chunks; merge chunks of one document and copies sharing a twin key."""
    groups, order = {}, []
    for c in cards:
        s, r = (int(x) for x in c["doc"].split(":"))
        gk = state["key"].get((s, r), c["doc"])
        if gk not in groups:
            groups[gk] = dict(best=c, chunks=[], also_in=[])
            order.append(gk)
        g = groups[gk]
        if c["doc"] == g["best"]["doc"]:
            g["chunks"].append(c["chunk"] + 1)
        elif c["doc"] not in g["also_in"]:
            g["also_in"].append(c["doc"])
    out = []
    for gk in order:
        g, b = groups[gk], groups[gk]["best"]
        doc_type, title = split_title(b["title"])
        out.append(dict(doc=b["doc"], doc_type=doc_type, title=title, year=b["year"],
                        script=b["script"], repeal_stub=b["repeal_stub"],
                        lexuz_comment=b["lexuz_comment"],
                        matching_chunks=sorted(g["chunks"]), n_chunks=b["n_chunks"],
                        also_in=g["also_in"], score=round(b["score"], 4),
                        snippet=b["snippet"]))
    return out


@app.get("/health")
def health():
    return {"ok": "R" in state}


@app.get("/search")
def search(q: str = Query(..., min_length=3), k: int = Query(5, ge=1, le=10)):
    with lock:  # the embedding model is not meant for concurrent calls
        cards = state["R"].search(q, k=50)  # all fused candidates; grouping decides how many documents
    return {"query": q, "notice": NOTICE, "results": group_by_document(cards)[:k]}
