"""
numerical_summarization.py
Patrón Numerical Summarization (media y desviación típica por clave).

Escenario: lecturas de temperatura (°C, datos SINTÉTICOS con semilla fija) de
5 estaciones de Loja, guardadas en un archivo por mes. La frecuencia de muestreo
aumentó con el tiempo (1, 4 y 12 lecturas por hora), así que los splits tienen
tamaños muy distintos y medias distintas (estacionalidad). Ese es justo el caso
en que promediar promedios dentro de un Combiner produce un resultado sesgado.

Se implementan tres variantes:
  A) INCORRECTA: el Combiner emite la media parcial y el Reducer promedia medias.
  B) CORRECTA:   vector de estado (n, S, Q) = (conteo, suma, suma de cuadrados).
  C) CORRECTA y numéricamente estable: (n, mu, M2) con la fusión de Chan et al.

Las aserciones comparan B y C contra la verdad terreno calculada sin
MapReduce con el módulo `statistics`, y certifican que A NO coincide.

Uso: python3 numerical_summarization.py
"""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from functools import reduce

from mr_engine import run_job

SEED = 20261206
STATIONS = ["UIDE", "Centro", "Norte", "Sur", "Vilcabamba"]
BASE = {"UIDE": 16.4, "Centro": 17.1, "Norte": 16.0, "Sur": 16.8, "Vilcabamba": 21.3}
# (mes, lecturas por hora, desplazamiento estacional en °C)
MONTHS = [("2026-09", 1, -1.6), ("2026-10", 4, 0.0), ("2026-11", 12, 1.4)]
REL_TOL = 1e-9


# --------------------------------------------------------------------------- datos
def generate_dataset(seed: int = SEED) -> tuple[list[tuple[str, float]], list[int]]:
    rng = random.Random(seed)
    records, split_sizes = [], []
    for _month, per_hour, shift in MONTHS:
        block = []
        for day in range(30):
            for hour in range(24):
                diurnal = 4.0 * math.sin(2 * math.pi * (hour - 9) / 24)
                for _ in range(per_hour):
                    for st in STATIONS:
                        x = BASE[st] + shift + diurnal + rng.gauss(0, 1.2)
                        block.append((st, round(x, 2)))
        records.extend(block)
        split_sizes.append(len(block))  # un split por archivo mensual
    return records, split_sizes


def ground_truth(records):
    by_key = defaultdict(list)
    for k, x in records:
        by_key[k].append(x)
    return {k: {"n": len(v), "mean": statistics.fmean(v), "std": statistics.pstdev(v)}
            for k, v in by_key.items()}


# ------------------------------------------------- A) variante incorrecta
def map_raw(rec):
    k, x = rec
    yield k, x


def combine_mean(k, xs):            # ERROR: pierde el conteo
    yield k, sum(xs) / len(xs)


def reduce_mean_of_means(k, means):
    yield k, {"mean": sum(means) / len(means)}


# ------------------------------------------------- B) vector (n, S, Q)
def map_nsq(rec):
    k, x = rec
    yield k, (1, x, x * x)


def add_nsq(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def combine_nsq(k, vs):
    yield k, reduce(add_nsq, vs)


def reduce_nsq(k, vs):
    n, s, q = reduce(add_nsq, vs)
    mean = s / n
    var = max(q / n - mean * mean, 0.0)
    yield k, {"n": n, "mean": mean, "std": math.sqrt(var)}


# ------------------------------------------------- C) vector (n, mu, M2), Chan et al. (1983)
def map_chan(rec):
    k, x = rec
    yield k, (1, x, 0.0)


def merge_chan(a, b):
    na, ma, m2a = a
    nb, mb, m2b = b
    n = na + nb
    delta = mb - ma
    return (n, ma + delta * nb / n, m2a + m2b + delta * delta * na * nb / n)


def combine_chan(k, vs):
    yield k, reduce(merge_chan, vs)


def reduce_chan(k, vs):
    n, mu, m2 = reduce(merge_chan, vs)
    yield k, {"n": n, "mean": mu, "std": math.sqrt(m2 / n)}


# ------------------------------------------------- pruebas de propiedad
def random_tree_merge(states, merge, rng):
    """Fusiona estados en orden y agrupación aleatorios (prueba asociatividad y conmutatividad)."""
    pool = states[:]
    while len(pool) > 1:
        i, j = rng.sample(range(len(pool)), 2)
        a, b = pool[i], pool[j]
        pool = [p for t, p in enumerate(pool) if t not in (i, j)] + [merge(a, b)]
    return pool[0]


def property_test(values, trials, rng):
    true_mean, true_std = statistics.fmean(values), statistics.pstdev(values)
    ok_nsq = ok_chan = biased_mom = 0
    worst_mom = 0.0
    for _ in range(trials):
        k = rng.randint(2, 20)
        cuts = sorted(rng.sample(range(1, len(values)), k - 1))
        chunks = [values[a:b] for a, b in zip([0] + cuts, cuts + [len(values)])]
        # B
        st = [(len(c), sum(c), sum(x * x for x in c)) for c in chunks]
        n, s, q = random_tree_merge(st, add_nsq, rng)
        m = s / n
        ok_nsq += math.isclose(m, true_mean, rel_tol=REL_TOL) and \
            math.isclose(math.sqrt(q / n - m * m), true_std, rel_tol=1e-7)
        # C
        st = []
        for c in chunks:
            mc = statistics.fmean(c)
            st.append((len(c), mc, sum((x - mc) ** 2 for x in c)))
        n, mu, m2 = random_tree_merge(st, merge_chan, rng)
        ok_chan += math.isclose(mu, true_mean, rel_tol=REL_TOL) and \
            math.isclose(math.sqrt(m2 / n), true_std, rel_tol=REL_TOL)
        # A
        mom = statistics.fmean(statistics.fmean(c) for c in chunks)
        err = abs(mom - true_mean)
        worst_mom = max(worst_mom, err)
        biased_mom += err > 1e-6
    return ok_nsq, ok_chan, biased_mom, worst_mom


# --------------------------------------------------------------------------- main
def main():
    print("=" * 72)
    print("PATRÓN NUMERICAL SUMMARIZATION — media y desviación típica por estación")
    print("=" * 72)

    # Ejemplo mínimo a mano: splits {10,20,30} y {40}
    s1, s2 = [10, 20, 30], [40]
    mom = (statistics.fmean(s1) + statistics.fmean(s2)) / 2
    real = statistics.fmean(s1 + s2)
    vec = add_nsq((3, 60, 1400), (1, 40, 1600))
    print(f"Ejemplo mínimo: media de medias = {mom:.2f} | media real = {real:.2f} | "
          f"vector (n,S,Q) fusionado = {vec} -> media {vec[1] / vec[0]:.2f}")
    assert mom == 30.0 and real == 25.0 and vec[1] / vec[0] == real

    records, sizes = generate_dataset()
    truth = ground_truth(records)
    print(f"\nRegistros: {len(records):,} | splits (archivos mensuales): {sizes}")

    res_a, st_a = run_job(records, map_raw, reduce_mean_of_means, combine_mean, split_sizes=sizes)
    res_b, st_b = run_job(records, map_nsq, reduce_nsq, combine_nsq, split_sizes=sizes)
    res_c, st_c = run_job(records, map_chan, reduce_chan, combine_chan, split_sizes=sizes)
    res_nc, st_nc = run_job(records, map_nsq, reduce_nsq, None, split_sizes=sizes)

    print(f"\n{'Estación':<11}{'n':>8}{'media real':>12}{'(n,S,Q)':>11}{'(n,mu,M2)':>11}"
          f"{'media de medias':>17}{'sesgo':>9}{'σ real':>9}{'σ (n,S,Q)':>11}")
    table = {}
    for k in STATIONS:
        t, a, b, c = truth[k], res_a[k], res_b[k], res_c[k]
        bias = a["mean"] - t["mean"]
        print(f"{k:<11}{t['n']:>8,}{t['mean']:>12.4f}{b['mean']:>11.4f}{c['mean']:>11.4f}"
              f"{a['mean']:>17.4f}{bias:>+9.4f}{t['std']:>9.4f}{b['std']:>11.4f}")
        table[k] = {"truth": t, "nsq": b, "chan": c, "mean_of_means": a["mean"], "bias": bias}

        # ---- ASERCIONES contra la verdad terreno ----
        assert b["n"] == c["n"] == t["n"]
        assert math.isclose(b["mean"], t["mean"], rel_tol=REL_TOL)
        assert math.isclose(c["mean"], t["mean"], rel_tol=REL_TOL)
        assert math.isclose(b["std"], t["std"], rel_tol=1e-7)
        assert math.isclose(c["std"], t["std"], rel_tol=REL_TOL)
        assert res_nc[k] == b or math.isclose(res_nc[k]["mean"], b["mean"], rel_tol=REL_TOL)
        assert abs(bias) > 0.1, "la media de medias debería estar sesgada con splits desbalanceados"

    print("\nTráfico en la barrera de shuffle:")
    for name, st in [("sin Combiner", st_nc), ("Combiner (n,S,Q)", st_b)]:
        print(f"  {name:<18} map_out={st.map_output_records:>7,}  shuffle={st.shuffle_records:>7,}"
              f"  spill={st.spill_bytes:>10,} bytes")
    assert st_b.shuffle_records == len(sizes) * len(STATIONS)
    assert st_nc.shuffle_records == len(records)

    rng = random.Random(SEED)
    sample = [x for k, x in records if k == "UIDE"]
    trials = 300
    ok_b, ok_c, biased, worst = property_test(sample, trials, rng)
    print(f"\nPrueba de propiedad ({trials} particiones y árboles de fusión aleatorios, n={len(sample):,}):")
    print(f"  (n,S,Q) correcto en {ok_b}/{trials} | (n,mu,M2) correcto en {ok_c}/{trials} | "
          f"media de medias sesgada en {biased}/{trials} (peor error {worst:.4f} °C)")
    assert ok_b == trials and ok_c == trials and biased > 0.9 * trials

    print("\nOK: todas las aserciones pasaron.")
    with open("results/summarization_results.json", "w", encoding="utf-8") as fh:
        json.dump({"split_sizes": sizes, "stations": table,
                   "shuffle": {"sin_combiner": vars(st_nc), "combiner_nsq": vars(st_b)},
                   "property_test": {"trials": trials, "ok_nsq": ok_b, "ok_chan": ok_c,
                                     "biased_mean_of_means": biased, "worst_error": worst}},
                  fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
