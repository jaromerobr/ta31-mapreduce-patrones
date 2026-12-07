"""
spark_patterns.py
Los mismos dos patrones en Apache Spark (PySpark, modo local) y un experimento
pequeño de carga iterativa que imita la forma de la Figura 7 de Zaharia et al. (2012):
K consultas consecutivas sobre el mismo conjunto de datos.

  * Motor MapReduce (mr_engine): cada consulta vuelve a leer y parsear el CSV
    desde disco y serializa sus salidas intermedias (spill) a disco.
  * Spark: el RDD parseado se marca con .cache(); la 1.ª acción lo materializa
    en RAM y las siguientes reutilizan las particiones en memoria.

Las aserciones verifican que Spark produce exactamente la verdad terreno.
Uso: python3 spark_patterns.py   (requiere: pip install pyspark, Java 17+)
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import statistics
import sys
import time

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

import inverted_index as ii  # noqa: E402
import numerical_summarization as ns  # noqa: E402
from mr_engine import run_job  # noqa: E402

CSV_PATH = "data/temperaturas.csv"
COPIES = int(os.environ.get("TA_COPIES", 30))  # 30 semillas -> 1 836 000 lecturas
K_QUERIES = 10       # consultas iterativas
THRESHOLDS = [10 + i for i in range(K_QUERIES)]   # "lecturas por encima de θ °C"


def build_csv():
    rows = []
    for c in range(COPIES):
        recs, _ = ns.generate_dataset(seed=ns.SEED + c)
        rows.extend(recs)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    return rows


def parse(line: str):
    k, x = line.split(",")
    return k, float(x)


def add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def finish(v):
    n, s, q = v
    m = s / n
    return {"n": n, "mean": m, "std": math.sqrt(max(q / n - m * m, 0.0))}


def truth_for(rows, theta):
    """Verdad terreno en dos pasadas con math.fsum (suma exacta), sin MapReduce."""
    by_key = {}
    for k, x in rows:
        if x > theta:
            by_key.setdefault(k, []).append(x)
    out = {}
    for k, v in by_key.items():
        m = math.fsum(v) / len(v)
        out[k] = {"n": len(v), "mean": m, "std": math.sqrt(math.fsum((x - m) ** 2 for x in v) / len(v))}
    return out


def check(result, truth):
    assert set(result) == set(truth)
    for k in truth:
        assert result[k]["n"] == truth[k]["n"]
        assert math.isclose(result[k]["mean"], truth[k]["mean"], rel_tol=1e-9)
        assert math.isclose(result[k]["std"], truth[k]["std"], rel_tol=1e-6)


def mr_query(theta):
    """Un trabajo MapReduce completo: lee de disco, filtra, (n,S,Q), spill, reduce."""
    records = [parse(line) for line in open(CSV_PATH, encoding="utf-8")]
    def mapper(rec):
        if rec[1] > theta:
            yield rec[0], (1, rec[1], rec[1] * rec[1])
    out, st = run_job(records, mapper, ns.reduce_nsq, ns.combine_nsq, n_splits=8, n_reducers=2)
    return out, st


def main():
    print("=" * 72)
    print("SPARK vs MOTOR MAPREDUCE EN DISCO — mismos patrones, mismas aserciones")
    print("=" * 72)
    rows = build_csv()
    print(f"CSV: {len(rows):,} lecturas ({os.path.getsize(CSV_PATH) / 1e6:.1f} MB) | "
          f"CPU: {os.cpu_count()} núcleos | Python {platform.python_version()}")

    spark = (SparkSession.builder.master("local[*]").appName("TA-3.1")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    sc = spark.sparkContext
    for f in ("mr_engine.py", "numerical_summarization.py", "inverted_index.py"):
        sc.addPyFile(f)
    print(f"Spark {spark.version} | paralelismo por defecto: {sc.defaultParallelism}")

    # ---------------- Patrón 1 en Spark: reduceByKey con vector (n,S,Q) ----------------
    data = sc.textFile(CSV_PATH, minPartitions=8).map(parse).cache()

    df = spark.read.csv(CSV_PATH, schema="estacion STRING, x DOUBLE").cache()

    mr_times, sp_times, df_times = [], [], []
    for i, theta in enumerate(THRESHOLDS):
        truth = truth_for(rows, theta)

        t0 = time.perf_counter()
        mr_out, mr_st = mr_query(theta)
        mr_times.append(time.perf_counter() - t0)
        check(mr_out, truth)

        t0 = time.perf_counter()
        sp_out = (data.filter(lambda r, th=theta: r[1] > th)
                  .mapValues(lambda x: (1, x, x * x))
                  .reduceByKey(add3)              # combina en el lado map, como un Combiner
                  .mapValues(finish).collectAsMap())
        sp_times.append(time.perf_counter() - t0)
        check(sp_out, truth)

        t0 = time.perf_counter()
        agg = (df.where(F.col("x") > theta).groupBy("estacion")
               .agg(F.count("x").alias("n"), F.sum("x").alias("s"), F.sum(F.col("x") * F.col("x")).alias("q"))
               .collect())
        df_times.append(time.perf_counter() - t0)
        check({r["estacion"]: finish((r["n"], r["s"], r["q"])) for r in agg}, truth)

    print(f"\nCarga iterativa: {K_QUERIES} consultas (media y σ por estación con x > θ, θ = 10..19 °C)")
    print(f"{'iter':>5}{'MR disco (s)':>14}{'RDD cache (s)':>15}{'DataFrame cache (s)':>21}")
    for i, (a, b, c) in enumerate(zip(mr_times, sp_times, df_times), 1):
        print(f"{i:>5}{a:>14.3f}{b:>15.3f}{c:>21.3f}")
    mr_rest = statistics.fmean(mr_times[1:])
    sp_rest = statistics.fmean(sp_times[1:])
    df_rest = statistics.fmean(df_times[1:])
    print(f"Promedio iteraciones 2..{K_QUERIES}: MR {mr_rest:.3f} s | RDD {sp_rest:.3f} s "
          f"({mr_rest / sp_rest:.1f}x) | DataFrame {df_rest:.3f} s ({mr_rest / df_rest:.1f}x)")
    print(f"Total: MR {sum(mr_times):.2f} s | RDD {sum(sp_times):.2f} s | DataFrame {sum(df_times):.2f} s")
    print(f"Spill a disco por consulta en el motor MR (con Combiner): {mr_st.spill_bytes:,} bytes")

    # ---------------- Patrón 2 en Spark: índice invertido ----------------
    docs = ii.load_corpus("data/docs")
    truth_idx, _ = ii.brute_force_index(docs)
    sp_idx = (sc.parallelize(docs, 3)
              .flatMap(ii.map_index)
              .groupByKey()
              .flatMap(lambda kv: ii.reduce_index(kv[0], list(kv[1])))
              .collectAsMap())
    assert sp_idx == truth_idx, "índice invertido en Spark distinto de la verdad terreno"
    print(f"\nÍndice invertido en Spark: {len(sp_idx)} términos, idéntico a la verdad terreno")
    print(f"Linaje (DAG) del índice:\n{sc.parallelize(docs, 3).flatMap(ii.map_index).groupByKey().toDebugString().decode()}")

    print("\nOK: todas las aserciones pasaron.")
    with open("results/spark_vs_mr.json", "w", encoding="utf-8") as fh:
        json.dump({"rows": len(rows), "cpu": os.cpu_count(), "spark": spark.version,
                   "mr_times": mr_times, "spark_times": sp_times,
                   "df_times": df_times, "mr_rest_mean": mr_rest, "spark_rest_mean": sp_rest, "df_rest_mean": df_rest}, fh, indent=2)
    spark.stop()


if __name__ == "__main__":
    main()
