"""
inverted_index.py
Patrón Inverted Index para un motor de búsqueda sobre una colección de textos.

Entrada : (doc_id, texto)                      -- un registro por documento
Map     : (doc_id, texto) -> [(t, (doc_id, tf, posiciones))]  para cada término t del documento
          (agregación "in-mapper": un solo par por término y documento)
Reduce  : (t, [(doc_id, tf, pos), ...]) -> (t, (df, cf, postings ordenados por doc_id))

Se valida contra un índice construido por fuerza bruta (verdad terreno) y se
comprueban consultas booleanas AND contra una búsqueda lineal sobre los textos.

Uso: python3 inverted_index.py [carpeta_docs]
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from collections import defaultdict

from mr_engine import run_job

STOPWORDS = set("""a al con de del el en es esa ese esta la las lo los no o para pero por que se
si sin solo su sus un una y cada cuando donde hasta ninguna""".split())
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def normalize(term: str) -> str:
    """minúsculas + sin tildes, para que 'Índice' e 'indice' sean el mismo término."""
    nfkd = unicodedata.normalize("NFKD", term.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    return [t for t in (normalize(w) for w in TOKEN_RE.findall(text)) if t not in STOPWORDS]


def load_corpus(folder: str) -> list[tuple[str, str]]:
    docs = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".txt"):
            with open(os.path.join(folder, name), encoding="utf-8") as fh:
                docs.append((name.removesuffix(".txt"), fh.read()))
    return docs


# ------------------------------------------------------------------ MapReduce
def map_index(record):
    doc_id, text = record
    positions: dict[str, list[int]] = defaultdict(list)
    for pos, term in enumerate(tokenize(text)):
        positions[term].append(pos)
    for term, pos_list in positions.items():
        yield term, (doc_id, len(pos_list), tuple(pos_list))


def reduce_index(term, postings):
    postings = sorted(postings, key=lambda p: p[0])          # orden por doc_id
    df = len(postings)
    cf = sum(p[1] for p in postings)
    yield term, (df, cf, tuple(postings))


# ------------------------------------------------------------------ verdad terreno
def brute_force_index(docs):
    tokenized = {d: tokenize(t) for d, t in docs}
    vocab = sorted({t for toks in tokenized.values() for t in toks})
    index = {}
    for term in vocab:
        postings = []
        for d in sorted(tokenized):
            pos = tuple(i for i, t in enumerate(tokenized[d]) if t == term)
            if pos:
                postings.append((d, len(pos), pos))
        index[term] = (len(postings), sum(p[1] for p in postings), tuple(postings))
    return index, tokenized


def query_and(index, query: str) -> list[str]:
    """Intersección de listas de postings (ordenadas) para una consulta booleana AND."""
    terms = tokenize(query)
    lists = [[p[0] for p in index[t][2]] if t in index else [] for t in terms]
    lists.sort(key=len)                                       # empezar por la más corta
    result = lists[0] if lists else []
    for other in lists[1:]:
        i = j = 0
        merged = []
        while i < len(result) and j < len(other):
            if result[i] == other[j]:
                merged.append(result[i]); i += 1; j += 1
            elif result[i] < other[j]:
                i += 1
            else:
                j += 1
        result = merged
    return result


def linear_search(tokenized, query: str) -> list[str]:
    terms = set(tokenize(query))
    return sorted(d for d, toks in tokenized.items() if terms <= set(toks))


# ------------------------------------------------------------------ main
def main(folder: str = "data/docs"):
    print("=" * 72)
    print("PATRÓN INVERTED INDEX — motor de búsqueda sobre", folder)
    print("=" * 72)
    docs = load_corpus(folder)
    index, stats = run_job(docs, map_index, reduce_index, combiner=None, n_splits=3, n_reducers=2)
    truth, tokenized = brute_force_index(docs)
    total_tokens = sum(len(t) for t in tokenized.values())

    print(f"Documentos: {len(docs)} | tokens útiles: {total_tokens} | vocabulario: {len(index)} términos")
    print(f"Pares (término, posting) emitidos por Map: {stats.map_output_records} | "
          f"registros en shuffle: {stats.shuffle_records} | spill: {stats.spill_bytes:,} bytes")

    # ---- ASERCIONES ----
    assert index == truth, "el índice MapReduce no coincide con la verdad terreno"
    assert sum(cf for _, cf, _ in index.values()) == total_tokens
    assert all([p[0] for p in post] == sorted(p[0] for p in post) for _, _, post in index.values())
    assert all(df == len(post) for df, _, post in index.values())
    assert stats.map_output_records == sum(len(set(t)) for t in tokenized.values())

    print("\nTérminos con mayor frecuencia documental (df):")
    top = sorted(index.items(), key=lambda kv: (-kv[1][0], kv[0]))[:6]
    for term, (df, cf, post) in top:
        print(f"  {term:<12} df={df:<3} cf={cf:<3} postings={[f'{d}:{tf}' for d, tf, _ in post]}")

    queries = ["datos memoria", "shuffle reduce", "postings término", "spark linaje", "hadoop disco iterativos",
               "loja python"]
    print("\nConsultas booleanas AND (índice vs búsqueda lineal):")
    results = {}
    for q in queries:
        got, expected = query_and(index, q), linear_search(tokenized, q)
        print(f"  '{q}': {got}")
        assert got == expected, f"consulta '{q}' no coincide"
        results[q] = got

    print("\nOK: todas las aserciones pasaron.")
    with open("results/inverted_index.json", "w", encoding="utf-8") as fh:
        json.dump({"docs": len(docs), "tokens": total_tokens, "vocab": len(index),
                   "map_output_records": stats.map_output_records, "queries": results,
                   "index": {t: {"df": v[0], "cf": v[1], "postings": [[d, tf, list(p)] for d, tf, p in v[2]]}
                             for t, v in sorted(index.items())}},
                  fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/docs")
