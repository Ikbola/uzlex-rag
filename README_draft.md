# uzlex-rag

Retrieval-first question answering over Uzbek legislation (Lex.uz), working across Latin and Cyrillic scripts.

> A research and learning project over a fixed snapshot. **Not legal advice.** The corpus contains several versions of many rules, and the system does not track which version is currently in force. Check lex.uz for the current text.

## What it does

- Takes a question in Uzbek, written in either Latin or Cyrillic script.
- Finds relevant passages in a Lex.uz snapshot regardless of the script the document is stored in.
- `GET /search`: returns documents (not raw chunks), with Latin/Cyrillic twin copies merged, plus year, script, document type and a repeal-stub flag.
- `GET /answer`: generates a short answer from the top passages with numbered citations. It abstains (`NOT_FOUND`) when the sources do not contain the answer, flags answers that mix scripts inside a word, and falls back to retrieval-only results when the language model is unavailable.

## Data

Source: the Lex.uz slice of the Ministry Uzbek Language Corpus (`Digitaluz/uzbek-language-corpus`, v1.4, 136 Parquet shards).

After excluding documents by status, repeal stubs, duplicates and privacy-sensitive text (chunks containing a birth date are dropped), the index holds **44,318 documents** split into **350,319 chunks** of 200 words with a stride of 160.

## Pipeline

1. **Script normalization.** Cyrillic is transliterated to Latin, apostrophe variants are folded together, and a vowel-aware rule handles the letter "ц". Every text and every query is reduced to one retrieval key, so a Cyrillic question and a Latin passage can match.
2. **Twin detection.** Latin and Cyrillic copies of the same document are linked by a hash of the first 25 normalized tokens. Twins that have a page header in front of the text are missed.
3. **Candidate retrieval.** BM25 (k1 = 1.2, b = 0.75) over 7-letter word prefixes (a cheap stemmer for a suffix-heavy language) returns the top 50 chunks.
4. **Reranking and fusion.** `multilingual-e5-base` embeds the normalized text of those 50 chunks, and the BM25 and dense rankings are merged with reciprocal rank fusion (k = 60).
5. **Answer layer.** The top 6 chunks are given to a language model as numbered sources. The prompt requires citations, abstention when the sources lack the answer, a single script per answer, and no claim that a rule is currently in force.

## Retrieval study

**Evaluation set.** 36 questions in three buckets of 12:

| bucket | question | passage the answer comes from |
|---|---|---|
| A | Latin | Latin document |
| B | Latin | Cyrillic document |
| C | Cyrillic | Latin document |

The questions were drafted by an LLM (Claude) from passages in the corpus and reviewed by the author, a native Uzbek speaker. Questions that copied a five-word phrase from their passage were rewritten, so that keyword overlap alone cannot solve them.

**Two metrics.**
- *Answer-based* (headline): a retrieved chunk counts as relevant if its normalized text contains a short phrase from the gold passage. This tests whether the chunk that would be given to a language model actually contains the answer.
- *Strict*: the rank of the gold document after merging twin copies. It is more generous, because a right document with the wrong chunk still counts.

Counts below are numbers of questions (out of 36) whose answer is found within the top k. The tables are generated from `results/baseline_*.csv` by `scripts/15a_results_tables.py`.

| method | answer@1 | answer@5 | answer@10 | strict@10 |
|---|---|---|---|---|
| BM25, whole words | 22 | 25 | 28 | 34 |
| BM25, 7-letter prefixes | 26 | 28 | 31 | 35 |
| e5-base dense, raw text | 9 | 19 | 23 | 23 |
| e5-base dense, normalized text | 12 | 28 | 32 | 34 |
| BM25 top-50 + e5 (raw) via RRF | 17 | 23 | 30 | 33 |
| **BM25 top-50 + e5 (normalized) via RRF (final)** | 24 | 29 | 34 | 34 |

Prefix length (BM25 only):

| prefix length | answer@1 | answer@5 | answer@10 | strict@10 |
|---|---|---|---|---|
| whole words | 22 | 25 | 28 | 34 |
| 4 | 21 | 29 | 31 | 35 |
| 5 | 20 | 26 | 30 | 35 |
| 6 | 21 | 28 | 30 | 34 |
| 7 | 26 | 28 | 31 | 35 |

By bucket (answer-based, 12 questions each, found at rank 1 / within the top 10):

| method | A (Latin to Latin) | B (Latin to Cyrillic) | C (Cyrillic to Latin) |
|---|---|---|---|
| BM25, whole words | 9 / 10 | 6 / 8 | 7 / 10 |
| BM25, 7-letter prefixes | 9 / 11 | 9 / 11 | 8 / 9 |
| e5-base dense, raw text | 6 / 11 | 3 / 5 | 0 / 7 |
| e5-base dense, normalized text | 3 / 10 | 5 / 10 | 4 / 12 |
| BM25 top-50 + e5 (raw) via RRF | 9 / 11 | 4 / 9 | 4 / 10 |
| **BM25 top-50 + e5 (normalized) via RRF (final)** | 9 / 11 | 9 / 11 | 6 / 12 |

**What the numbers show.**
- **Script normalization has by far the largest effect.** Dense retrieval on raw text works when question and document share a script (bucket A) and breaks across scripts (B and C). Normalizing the text first raises dense answer@10 from 23 to 32 and the hybrid's from 30 to 34.
- **The hybrid's advantage is concentrated in bucket C.** At rank 10 it matches BM25 with prefixes in A and B and finds 12 of 12 in C, against 9 of 12. At rank 1 it is slightly worse than BM25 alone (24 against 26). It was chosen because the answer layer reads the top 6 chunks, so ranks 5 to 10 matter more than rank 1.
- **Prefix length 7 helps mainly at rank 1.** By rank 10 the variants are within one to three questions of each other, and 7 was chosen on these same 36 questions, so the gain may be partly selection.
- **Strict is more generous than answer-based.** For whole-word BM25 at rank 10 it counts 34 questions, against 28 for answer-based, because it rewards finding the right document even when the returned chunk does not contain the answer.

**Caveat on sample size.** With 36 questions, one question is about 3 percentage points overall and about 8 within a bucket. Differences of one to three questions are suggestive, not conclusive.
