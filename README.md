# uzlex-rag

Retrieval-first question answering over Uzbek legislation (Lex.uz), working across Latin and Cyrillic scripts.

> A research and learning project over a fixed snapshot. **Not legal advice.** The corpus contains several versions of many rules, and the system does not track which version is currently in force. Check lex.uz for the current text.

## What it does

- Takes a question in Uzbek, written in either Latin or Cyrillic script.
- Finds relevant passages in a Lex.uz snapshot regardless of the script the document is stored in.
- `GET /search`: returns documents (not raw chunks), with Latin/Cyrillic twin copies merged, plus year, script, document type and a repeal-stub flag.
- `GET /answer`: generates a short answer from the top passages with numbered citations. It abstains (`NOT_FOUND`) when the sources do not contain the answer, flags answers that mix scripts inside a word, and falls back to retrieval-only results when the language model is unavailable.


## Example

A real run of `scripts/demo.py` against the API. The question is in Cyrillic, every source is a Latin-script document, and the answer comes back in Cyrillic with citations and the source year. (Model: `claude-haiku-5-5`; the answer is one of the 17 saved in the evaluation run.)

```text
QUESTION: Агар фермер хўжалиги 1997 йилдан кейин рўйхатдан ўтган бўлса, унга харид квотаси белгилашда пахта ва дон ҳажми қайси муддат учун ҳисобга олинади?
MODE: answer | STATUS: ANSWERED | model: claude-haiku-5-5

ANSWER:
1997 йилдан кейин ташкил этилган фермер хўжаликлари учун якка тартибдаги харид квотасини ҳисоблашда
пахта хом ашёси ва дон маҳсулотларининг ўртача йиллик ҳажми сифатида фермер хўжалиги рўйхатдан
ўтказилган пайтдан бошлаб амалда етиштирилган пахта хом ашёси ва дон маҳсулотларининг ўртача йиллик
ҳажми қабул қилинади [1].

Бу 2004 йилги манбадаги қоида бўлиб, ҳозирги кунда амалда эканлигини манба тасдиқламайди.

Таққослаш учун: 1997–2001 йилларда ташкил этилган қишлоқ хўжалиги корхоналари учун ўртача ҳажм
1997–2001 йиллар давридаги маълумотлар асосида олинади [1]. Янгидан ташкил этилаётган фермер
хўжаликлари учун эса ҳажм экин майдони, шу ерда ташкил этилаётган корхонанинг 1997–2001 йиллардаги
ўртача йиллик ҳосилдорлиги ва ер сифати (тупроқ бонитети) асосида ҳисобланади [2].

Манбаларда фермер хўжалиги рўйхатдан ўтган пайтдан кейинги аниқ муддат (масалан, неча йиллик давр)
кўрсатилмаган, шу сабабли бу маълумот етарли эмас [1].

Бу маълумот ахборот учун бўлиб, юридик маслаҳат ҳисобланмайди.

SOURCES (number | year | script | cited | document):
  [1] 2004 | Latin | cited | Oʻzbekiston Respublikasi Vazirlar Mahkamasining qarori OSIYO TARAQQIYOT BANKI HAMDA XALQAR
  [2] 2004 | Latin | cited | Oʻzbekiston Respublikasi Vazirlar Mahkamasining qarori OSIYO TARAQQIYOT BANKI HAMDA XALQAR
  [3] 2004 | Latin | - | Oʻzbekiston Respublikasi Vazirlar Mahkamasining qarori OSIYO TARAQQIYOT BANKI HAMDA XALQAR
  [4] 2004 | Latin | - | Oʻzbekiston Respublikasi Vazirlar Mahkamasining qarori OSIYO TARAQQIYOT BANKI HAMDA XALQAR
  [5] 2004 | Latin | - | Oʻzbekiston Respublikasi Vazirlar Mahkamasining qarori OSIYO TARAQQIYOT BANKI HAMDA XALQAR
  [6] 2004 | Latin | - | Oʻzbekiston Respublikasi Vazirlar Mahkamasining qarori OSIYO TARAQQIYOT BANKI HAMDA XALQAR
```

The first paragraph gives the rule from the source. The closing paragraph adds a caution that the sources do not give an exact number of years, which is more hedged than needed. This is a single example chosen after reading the answer, so it shows the pipeline working, not how often it does; the evaluation section reports the counts. The answer is a rule from a 2004 document and the system does not know whether it is still in force.

## Data

Source: the Lex.uz slice of the Ministry Uzbek Language Corpus (`Digitaluz/uzbek-language-corpus`, v1.4, 136 Parquet shards). The whole corpus has 5,637,052 documents and about 6.06 billion words; Lex.uz makes up about 1.1% of the words.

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

## Answer layer evaluation

**Setup.** A sample of 12 eval questions (the first four of each bucket in `results/eval_questions.csv`) plus 5 control questions the corpus cannot answer (four in Latin, one in Cyrillic: the highest peak of Uzbekistan, bitcoin tax in 2030, a metro ticket price, property rights on Mars). The evaluation used `claude-haiku-5-5`. The free Gemini tier (`gemini-4-hydrogen`) could not finish a run: 17 questions ended in rate-limit and overload errors (HTTP 429 and 503), so the pipeline supports several providers and the evaluation used one reliable paid model. Per-answer results are in `results/answers_eval.csv`; the script is `scripts/13c_answer_eval.py`.

**Automatic checks per answer:** status (`ANSWERED` or `NOT_FOUND`), presence and validity of `[n]` citations, whether the answer is in the same script as the question, whether any word mixes Cyrillic and Latin letters, and whether the gold phrase appears in the 6 sources given to the model and in the sources the answer cites.

| check (final run) | result |
|---|---|
| eval questions answered / `NOT_FOUND` | 11 / 1 (of 12) |
| gold phrase present in the 6 sources the model saw | 10 of 12 |
| answered, and a cited chunk contains the gold phrase | 10 of 11 |
| answered although no source contained the gold phrase | 1 |
| answers with a citation / invalid citation numbers | 11 of 11 / 0 |
| answer script matches question script | 12 of 12 |
| answers with a word mixing both scripts | 0 |
| answers with any word in the other script (stricter check) | 0 of 17 (3 of 17 before the fix, all Cyrillic answers) |
| control questions correctly answered `NOT_FOUND` | 5 of 5 |

**How the final prompt came about.** The first full run had one Cyrillic question answered in Latin and one answer containing words that mix both scripts. The first problem was fixed by detecting the question's script in code and stating it in the prompt. A later, stricter check, which flags any word in the other script and not only words that mix both, found that 3 of the 5 Cyrillic-question answers contained a whole Latin word (for example a Latin word for "yield" inside a Cyrillic sentence), while none of the 12 Latin answers contained a Cyrillic word. The prompt now says that every word, including ordinary words from Latin sources, must be written in the answer's script, and the pipeline validates with the stricter check and retries once, naming the offending words; the API reports a `script_warning` if any remain. In the re-run, 0 of 17 answers were flagged and the retry fired once (`results/answers_eval.csv`; the earlier run is kept in `results/answers_eval_before_script_fix.csv`). With only five Cyrillic answers, and answers that vary between runs, this shows the fix working in one run, not a guarantee. A rule against inventing expansions of abbreviations was added after one answer did so. The prompt was changed after looking at failures on these same 12 questions, so the numbers describe the tuned pipeline on its development sample, not a held-out test.

**Failures, in detail.**
- *One answer faithful to a source, but not the intended one.* For a question about how many working days a review takes, the model answered 20, citing a 2025 decree whose stage table does say 20 days for that step. The question had been drawn from a passage that says 25. The model quoted a real document correctly, but it was not the passage the question came from, and the system gave no warning that other versions or documents may say something different.
- *One correct abstention caused by retrieval.* For a question about who may initiate a border checkpoint, the gold passage was not among the 6 chunks given to the model. The model said the sources do not name the initiators, which was true of what it saw.
- *Citations on abstentions.* On `NOT_FOUND` answers the model cites sources to explain what each one covers, so a citation there means "mentioned", not "supports a claim". Citations should be presented as evidence only when the status is `ANSWERED`.

**What was and was not checked by hand.** The three answers flagged by the automatic checks were compared with their gold passages by the author. The remaining answers were checked only by the automatic phrase test, which shows that the evidence was present and cited. It cannot show that an answer is correct.

## Limitations

- **Snapshot, not law.** The index is a fixed snapshot. Nothing here says whether a rule is currently in force, partial repeals and later amendments are not tracked, and the marker that Lex.uz uses for older editions ("Oldingi tahrirga qarang", "see the previous edition") is not interpreted. Not legal advice.
- **Several versions of the same rule.** The corpus contains multiple versions and near-duplicates of many rules. The sources shown to the model carry their year and the prompt asks for it to be mentioned, but nothing ranks by version. In a spot check, one answer combined provisions from documents of four different years.
- **Small, LLM-drafted evaluation.** 36 retrieval questions (12 per bucket) and 17 answer questions. The questions were drafted by an LLM and reviewed by the author. One question is about 3 points overall and about 8 within a bucket. The prefix length (7) was selected on the same questions that are reported, and there is no held-out set.
- **Source text quality.** Some words in the corpus are glued together, and tables in the original documents are flattened into running text, which makes numeric answers from tabular sources error-prone. Glued words appear in the sources and sometimes in answers.
- **Twin detection.** Latin and Cyrillic copies are linked by a hash of the first 25 normalized tokens, so twins with a page header in front are missed and can appear as two results.
- **One answer model evaluated.** Results are for one model on one day. LLM output varies between runs, and a fallback model that was tried earlier ignored the script instruction, which is why script handling is now decided in code.
- **No source links.** The corpus does not include URLs, so answers cite a document identifier and year, not a Lex.uz link.

## Possible next steps

Cross-encoder reranking, a stronger multilingual embedding model, different chunk sizes, version-aware ranking, source links, and a held-out evaluation set built by a second reviewer. A web interface is out of scope for this project.

## Run it yourself

Python 3.13. The corpus is downloaded from Hugging Face by the build scripts, so they need internet access. The index is not in the repository (`data/` is ignored), so build it first.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.

# 1. Build the data, in this order (each step reads the previous steps' files in data/)
python scripts/00_build_metadata_index.py   # corpus metadata + shard list
python scripts/02_fetch_lex_texts.py        # full text of the Lex.uz slice -> data/lex_texts.jsonl
python scripts/03_inspect_texts.py          # per-document features -> data/lex_features.parquet
python scripts/04_flag_and_chunk.py         # chunks -> data/chunks.parquet
python scripts/08_doc_flags.py              # per-document flags -> data/doc_flags.parquet
python scripts/09_build_index_chunks.py     # exclusions applied -> data/index_chunks.parquet
python scripts/10a_doc_keys.py              # twin keys -> data/doc_keys.parquet

# 2. Serve the API (BM25 counts and embeddings are built on first use and cached in data/)
uvicorn uzlex.api:app --port 8000
curl -s --get --data-urlencode "q=Yer solig'i stavkalari qanday belgilanadi?" http://127.0.0.1:8000/search
```

`/search` needs no API key. `/answer` calls a language model, chosen with environment variables:

| variable | meaning |
|---|---|
| `UZLEX_PROVIDER` | `anthropic`, `gemini` or `openai` (any OpenAI-compatible endpoint) |
| `UZLEX_MODEL` | model name at that provider |
| `UZLEX_FALLBACKS` | optional comma-separated fallback models (used by the evaluation script, not by the API) |
| `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` | key for the chosen provider |
| `UZLEX_BASE_URL`, `UZLEX_API_KEY` | for an OpenAI-compatible provider |
| `UZLEX_API_TIMEOUT` | seconds the API waits for the model (default 25) |

Without a working model, `/answer` returns the retrieved passages with `"mode": "retrieval_only"` and a message, instead of failing. Answers are cached in `data/answer_cache.jsonl`.

```bash
# Example: answers from a hosted model
export UZLEX_PROVIDER=anthropic UZLEX_MODEL="claude-haiku-5-5" ANTHROPIC_API_KEY="..."
uvicorn uzlex.api:app --port 8000
curl -s --get --data-urlencode "q=Doktorlik dissertatsiyasi avtoreferatiga ilova qilinadigan qisqacha ma'lumotnomada nimalar ko'rsatiladi?" http://127.0.0.1:8000/answer
```

**Evaluation.** `results/eval_questions.csv` (36 questions with gold passages and answer phrases) is in the repository. The experiment scripts `11c`, `11e` and `12b` write `results/baseline_*.csv`, `scripts/15a_results_tables.py` turns those into the tables above, and `scripts/13c_answer_eval.py` runs the answer-layer evaluation (it calls the model chosen by the variables above, so it costs money with a paid provider). Each script's header says what it does. Tests: `python -m pytest`.

**Reproducibility status.** Tested from a fresh clone with a new virtual environment built from `requirements.txt`: the 6 tests pass, `scripts/00_build_metadata_index.py` reproduces the metadata file exactly (5,637,052 documents; about 9 minutes, almost all of it network time) against the dataset's current main branch, and the API refuses to start without the index and says what to build. The scripts do not pin a dataset revision. Build steps `02` to `10a` and the experiment scripts produced the data and results reported here but have not been re-run from a clean clone.

## Retrospective

**Skills I gained**

- **Evaluating before tuning.** I built the evaluation set before choosing a retrieval method, with questions in three script combinations and a check that rejected questions copying phrases from their passage. I started with a document-level metric and found it too generous, because it counted right-document-wrong-chunk results as hits, so I added an answer-based metric that checks the chunk a language model would actually read.
- **Cross-script retrieval.** Uzbek is written in two scripts, and I built a normalization layer so that a Cyrillic question can find a Latin passage. An ablation showed that normalization mattered more than any other choice: dense retrieval on raw text missed the answer in cross-script questions, and on normalized text it found it.
- **Classical and neural retrieval together.** BM25 with prefix stemming for suffix-heavy morphology, `multilingual-e5-base` reranking, and reciprocal rank fusion, with recall-at-k analysis to decide where the pipeline loses answers.
- **Grounded generation.** Prompts that require citations and abstention, control questions the corpus cannot answer, automatic checks for invalid citations and mixed-script words, one corrective retry, and a provider-switchable client with a disk cache.
- **Building a service that degrades gracefully.** A FastAPI service that shares one loaded model safely, merges Latin and Cyrillic twin documents, times out slow model calls and returns retrieval-only results when the model is unavailable.
- **Engineering habits.** One commit per step, pinned requirements, a re-run check of the first build step, and keeping API keys out of the repository (I searched the full git history to confirm it).
- **Reporting honestly.** Every number in the README comes from a file in `results/`, and the limitations section says what the evidence can and cannot show.

**Gaps that remain**

- **Statistics.** The evaluation has 36 retrieval questions and 12 answer questions, with no confidence intervals. The prefix length and the prompt were tuned on the same questions that are reported, so the numbers are development results, not a held-out test.
- **A second reviewer.** An LLM drafted the questions and I was the only human reviewer. An independent annotator would make the evaluation much stronger.
- **Legal-text versions.** The corpus has several versions of many rules, and the system cannot tell which applies. One answer was faithful to its source but not the intended one. Version-aware ranking is the biggest gap between this and a tool someone could rely on.
- **Retrieval ceiling.** In 2 of 12 answer questions the evidence was missing from the 6 chunks the model saw. I did not try cross-encoder reranking, other chunk sizes or a stronger embedding model, and I used the embedding model as it comes, without fine-tuning.
- **Answer quality measurement.** The main check is whether a gold phrase appears in the cited source, which shows grounding but not correctness. I checked only the flagged answers by hand.
- **Deployment.** The service is not hosted, has no authentication, rate limiting or monitoring, and handles one retrieval at a time. There is a single test file, and most of the build steps have not been re-run from a clean clone.
