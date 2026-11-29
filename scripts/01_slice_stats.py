"""How big is the Lex.uz slice, and where does it live?"""
import pyarrow.parquet as pq

cat = ["source", "domain", "register", "script", "format_origin"]
m = pq.read_table("data/metadata.parquet", read_dictionary=cat).to_pandas()

lex = m[m.source == "Lex.uz"]
print("Lex.uz docs:", len(lex), "| words:", int(lex.word_count.sum()))

lex = lex[lex.word_count >= 30]
print("after dropping <30-word docs:", len(lex), "| words:", int(lex.word_count.sum()))
print("est. chunks at ~200 words each:", int(lex.word_count.sum() / 200))

def nz(s):
    return s[s > 0]

print("\nscript (docs):\n", nz(lex.script.value_counts()))
print("\nformat_origin:\n", nz(lex.format_origin.value_counts()))
print("\nregister:\n", nz(lex.register.value_counts()))
print("\ndomain:\n", nz(lex.domain.value_counts()))
print("\nword_count percentiles:\n", lex.word_count.quantile([.5, .9, .99]).round(0))
print("\npublication_year:\n", lex.publication_year.describe())
print("\nshards holding Lex.uz (shard: docs):\n", lex.shard.value_counts().sort_index())
