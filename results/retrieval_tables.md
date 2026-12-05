### Retrieval (36 questions; count of questions answered within the top k)

| method | answer@1 | answer@5 | answer@10 | strict@10 |
|---|---|---|---|---|
| BM25, whole words | 22 | 25 | 28 | 34 |
| BM25, 7-letter prefixes | 26 | 28 | 31 | 35 |
| e5-base dense, raw text | 9 | 19 | 23 | 23 |
| e5-base dense, normalized text | 12 | 28 | 32 | 34 |
| BM25 top-50 + e5 (raw) via RRF | 17 | 23 | 30 | 33 |
| BM25 top-50 + e5 (normalized) via RRF  <- final | 24 | 29 | 34 | 34 |

### Prefix length (BM25 only)

| prefix length | answer@1 | answer@5 | answer@10 | strict@10 |
|---|---|---|---|---|
| whole words | 22 | 25 | 28 | 34 |
| 4 | 21 | 29 | 31 | 35 |
| 5 | 20 | 26 | 30 | 35 |
| 6 | 21 | 28 | 30 | 34 |
| 7 | 26 | 28 | 31 | 35 |

### By bucket (answer-based, 12 questions each): @1 / @10

| method | bucket A | bucket B | bucket C |
|---|---|---|---|
| BM25, whole words | 9 / 10 | 6 / 8 | 7 / 10 |
| BM25, 7-letter prefixes | 9 / 11 | 9 / 11 | 8 / 9 |
| e5-base dense, raw text | 6 / 11 | 3 / 5 | 0 / 7 |
| e5-base dense, normalized text | 3 / 10 | 5 / 10 | 4 / 12 |
| BM25 top-50 + e5 (raw) via RRF | 9 / 11 | 4 / 9 | 4 / 10 |
| BM25 top-50 + e5 (normalized) via RRF  <- final | 9 / 11 | 9 / 11 | 6 / 12 |
