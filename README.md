# TA-3.1 — Patrones MapReduce: Numerical Summarization e Inverted Index

Prácticas y Herramientas de Big Data · UIDE Loja · James Romero

## Contenido

| Archivo | Qué hace |
|---|---|
| `mr_engine.py` | Motor MapReduce local: splits → Map → Combiner → particionado (crc32) → *spill* a disco con pickle → shuffle/sort → Reduce. Mide registros y bytes que cruzan el shuffle. |
| `numerical_summarization.py` | Media y desviación típica por estación con tres variantes: media de medias (incorrecta), vector `(n, S, Q)` y vector `(n, μ, M2)` (fusión de Chan et al.). Aserciones contra la verdad terreno + prueba de propiedad con 300 particiones/árboles de fusión aleatorios. |
| `inverted_index.py` | Índice invertido posicional sobre `data/docs/` (12 documentos). Aserciones contra un índice por fuerza bruta y consultas booleanas AND contra búsqueda lineal. |
| `spark_patterns.py` | Ambos patrones en PySpark (`reduceByKey`, DataFrame, `groupByKey`) + carga iterativa de 10 consultas: motor MR en disco vs RDD en caché vs DataFrame en caché. |
| `results/` | Salidas de consola y JSON de nuestra ejecución. |

Los datos de temperatura son **sintéticos** (semilla fija `20261206`), así que cualquier ejecución reproduce los mismos valores estadísticos. Los tiempos dependen de la máquina.

## Ejecución

```bash
pip install -r requirements.txt      # solo para spark_patterns.py (requiere Java 17+)
python3 numerical_summarization.py
python3 inverted_index.py
python3 spark_patterns.py            # 1 836 000 lecturas
TA_COPIES=10 python3 spark_patterns.py   # 612 000 lecturas (escala pequeña)
```

Cada script termina con `OK: todas las aserciones pasaron.`; si alguna salida agregada no coincide con la verdad terreno, el script se detiene con `AssertionError`.

## Entorno de nuestra ejecución

Python 3.13, PySpark 4.3.0 (`local[*]`), OpenJDK 21, 2 núcleos.
