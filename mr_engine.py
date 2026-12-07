"""
mr_engine.py
Motor MapReduce local y didáctico (un solo proceso) que reproduce las fases
del modelo de Dean & Ghemawat (2004):

    input splits -> Map -> [Combiner] -> particionado -> spill a disco
    -> shuffle/sort -> Reduce -> salida

Las salidas intermedias de cada tarea Map se serializan con pickle en un
directorio temporal (como los "spill files" de Hadoop) y las tareas Reduce
las vuelven a leer desde disco. Así podemos medir cuántos registros y bytes
cruzan la barrera de shuffle con y sin Combiner.
"""
from __future__ import annotations

import os
import pickle
import tempfile
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

KV = tuple[Any, Any]
Mapper = Callable[[Any], Iterable[KV]]
Combiner = Callable[[Any, list], Iterable[KV]]
Reducer = Callable[[Any, list], Iterable[KV]]


@dataclass
class JobStats:
    map_input_records: int = 0
    map_output_records: int = 0
    combine_output_records: int = 0
    shuffle_records: int = 0
    spill_bytes: int = 0
    reduce_output_records: int = 0
    per_split_sizes: list[int] = field(default_factory=list)


def partition(key: Any, n_reducers: int) -> int:
    """Particionador determinista (crc32), equivalente a HashPartitioner."""
    return zlib.crc32(repr(key).encode("utf-8")) % n_reducers


def make_splits(records: list, n_splits: int, sizes: list[int] | None = None) -> list[list]:
    """Divide la entrada en splits. Si se pasan `sizes`, los splits son
    desbalanceados a propósito (útil para exponer el sesgo de promediar promedios)."""
    if sizes:
        assert sum(sizes) == len(records), "los tamaños de split deben cubrir toda la entrada"
        out, i = [], 0
        for s in sizes:
            out.append(records[i:i + s])
            i += s
        return out
    step = -(-len(records) // n_splits)  # techo
    return [records[i:i + step] for i in range(0, len(records), step)]


def _group(pairs: Iterable[KV]) -> dict:
    g: dict = defaultdict(list)
    for k, v in pairs:
        g[k].append(v)
    return g


def run_job(records: list, mapper: Mapper, reducer: Reducer, combiner: Combiner | None = None,
            n_splits: int = 4, n_reducers: int = 2, split_sizes: list[int] | None = None
            ) -> tuple[dict, JobStats]:
    stats = JobStats()
    splits = make_splits(records, n_splits, split_sizes)
    stats.per_split_sizes = [len(s) for s in splits]

    with tempfile.TemporaryDirectory(prefix="mr_spill_") as spill_dir:
        # ---------------- Fase Map (+ Combiner local por split) ----------------
        for m, split in enumerate(splits):
            emitted: list[KV] = []
            for rec in split:
                stats.map_input_records += 1
                emitted.extend(mapper(rec))
            stats.map_output_records += len(emitted)

            if combiner is not None:
                combined: list[KV] = []
                for k, vs in _group(emitted).items():
                    combined.extend(combiner(k, vs))
                emitted = combined
            stats.combine_output_records += len(emitted)

            buckets: list[list[KV]] = [[] for _ in range(n_reducers)]
            for k, v in emitted:
                buckets[partition(k, n_reducers)].append((k, v))
            for r, bucket in enumerate(buckets):
                path = os.path.join(spill_dir, f"map-{m:03d}-part-{r:03d}.pkl")
                with open(path, "wb") as fh:
                    pickle.dump(bucket, fh, protocol=pickle.HIGHEST_PROTOCOL)
                stats.spill_bytes += os.path.getsize(path)

        # ---------------- Shuffle + Sort + Reduce ----------------
        output: dict = {}
        for r in range(n_reducers):
            fetched: list[KV] = []
            for m in range(len(splits)):
                path = os.path.join(spill_dir, f"map-{m:03d}-part-{r:03d}.pkl")
                with open(path, "rb") as fh:
                    fetched.extend(pickle.load(fh))
            stats.shuffle_records += len(fetched)
            fetched.sort(key=lambda kv: repr(kv[0]))  # orden por clave (sort-merge)
            for k, vs in _group(fetched).items():
                for out_k, out_v in reducer(k, vs):
                    output[out_k] = out_v
                    stats.reduce_output_records += 1
    return output, stats


def iter_lines(path: str) -> Iterator[str]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            yield line.rstrip("\n")
