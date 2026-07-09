# Section 7 — Using Pandas API on Spark

Study notes for the *Databricks Certified Associate Developer for Apache Spark* exam.
Focus: **concepts, the "why", and the decisions** — not practice questions.

> **The one thing to keep straight:** this section bundles **two separate tools** that both mix "pandas" with "Spark" but solve *different* problems. Don't blur them.
>
> | Tool | Replaces… | Problem it solves |
> |---|---|---|
> | **Pandas API on Spark** (`pyspark.pandas`) | how you *write DataFrame code* | pandas doesn't scale past one machine |
> | **Pandas UDFs** (`@pandas_udf`) | how a *custom function executes* | regular Python UDFs are slow (row-by-row) |

---

## Part 1 — Pandas API on Spark

### The problem it solves

Plain pandas is **single-machine, in-memory**. It has no parallelism and is bounded by one machine's RAM, so it falls over on large datasets.

Plain PySpark scales, but its DataFrame API (`df.select()`, `df.groupBy().agg()`) is a *different* API from pandas. Teams with existing pandas code or pandas-fluent people had to rewrite everything to move to Spark.

### The fix

`pyspark.pandas` (formerly the **Koalas** project, merged into Spark 3.2+) gives you **pandas syntax that executes as distributed Spark operations** under the hood.

```python
import pyspark.pandas as ps

psdf = ps.read_csv("s3://bucket/huge_file.csv")
psdf.groupby("category")["sales"].mean()   # pandas syntax → runs distributed on Spark
```

### The core advantage (what the exam wants)

**Keep pandas-familiar code, get Spark's scale, with minimal code change.** You reuse existing pandas logic and skills, but the data and computation are distributed like a normal Spark DataFrame.

### The tradeoffs (equally important — the exam tests the limits, not just the pitch)

1. **Not every pandas operation ports cleanly.** Anything that depends on **global row order** or **single-threaded stateful logic** doesn't parallelize:
   - *Global row order* — e.g. a running total (`cumsum`): to compute row N you need the exact ordered sum of all prior rows. Across a distributed cluster the data is split and unordered, so workers would have to wait on and hand results to each other — that's not parallel anymore.
   - *Single-threaded state* — e.g. a running counter / "flag first duplicate" using one shared Python object: on Spark each worker gets its own copy of that state, so they don't see each other's updates → wrong answers.
   - Spark's answers for these: **window functions**, **`applyInPandas`**, **accumulators** (see Part 2 / Section 3).

2. **The hidden index cost.** pandas relies on a **row index** for alignment, `.loc[]`, index-based joins, etc. Spark DataFrames have **no native row index** (rows are unordered by default), so `pyspark.pandas` has to *simulate* one — which carries a real performance cost. (Config lever: `compute.default_index_type` — `distributed` is cheap; `sequence` gives a global order but is slower.) This is the deeper version of "not everything transfers cleanly."

### The three DataFrame types — know them cold

| Type | Distributed? | API style |
|---|---|---|
| `pandas.DataFrame` | ❌ single machine | pandas |
| `pyspark.sql.DataFrame` | ✅ | Spark-native (`.select`, `.filter`) |
| `pyspark.pandas.DataFrame` | ✅ | pandas-style, runs on Spark |

**Conversions:**

```python
spark_df.pandas_api()        # Spark DF        → Pandas-on-Spark DF
psdf.to_spark()              # Pandas-on-Spark DF → Spark DF
spark_df.toPandas()          # Spark DF        → LOCAL pandas DF  ⚠️ pulls ALL data to driver
```

> ⚠️ **`toPandas()` is the dangerous one.** It collects the entire dataset onto the **driver**, so on a large DataFrame it can **OOM the driver**. Any exam question describing "the risk of converting back to a Pandas DataFrame" is pointing at exactly this.

### Apache Arrow — the plumbing that makes conversions fast

Moving data between JVM-based Spark and Python is normally slow (row-by-row serialization). **Arrow** is a columnar in-memory format both sides understand, so data moves in **batches** instead of row-by-row.

**Config to memorize verbatim:**
```
spark.sql.execution.arrow.pyspark.enabled = true
```
Affects `toPandas()`, `createDataFrame()` from pandas, and pandas UDFs.

---

## Part 2 — Pandas UDFs (`@pandas_udf`)

### The problem it solves

A **regular Python UDF** (`sf.udf(func, ReturnType())`) processes **one row at a time**, serializing each row between the JVM and the Python worker. That per-row overhead is brutal at scale — the classic "PySpark UDFs are slow" complaint.

### The fix

A **Pandas UDF** operates on **batches** of data as `pandas.Series`, moved via **Arrow**. Spark runs it by splitting data into batches, calling the function per batch, and concatenating the results. Same distributed execution, far less serialization overhead.

### How Spark picks the UDF "flavor": the type hint

Unlike a regular UDF, **Spark reads the function's type hints** to decide how to execute a pandas UDF. Get the hint wrong and you get `[UNSUPPORTED_SIGNATURE]`. The function name doesn't matter; the **input/output types do**.

```python
import pandas as pd
from pyspark.sql.functions import pandas_udf

# Series → Series (the standard scalar pandas UDF)
@pandas_udf("string")
def to_upper(s: pd.Series) -> pd.Series:
    return s.str.upper()
```

**Converting `udf` → `pandas_udf` is NOT just a function swap** — the signature must change from scalar Python types to `pd.Series`:

```python
# ❌ regular UDF signature — throws UNSUPPORTED_SIGNATURE under pandas_udf
def f(raw: str) -> str: ...

# ✅ scalar pandas UDF signature
def f(s: pd.Series) -> pd.Series: ...
```

### The pandas UDF patterns (recognize by signature)

| Signature (type hint) | Name | When to use |
|---|---|---|
| `pd.Series -> pd.Series` | Series → Series | Standard vectorized column transform (use with `select`, `withColumn`) |
| `Iterator[pd.Series] -> Iterator[pd.Series]` | Iterator of Series | Same as above **but** you need expensive one-time setup per batch, or to stream large partitions to control memory |
| `pd.Series -> scalar` (e.g. `-> float`) | Series → Scalar | Grouped aggregation (`groupBy().agg()`) or window functions |

**The Iterator pattern — the classic exam scenario.** Use it when you must **initialize an expensive resource once, not per row** (e.g. load an ML model, open a connection):

```python
from typing import Iterator

@pandas_udf("string")
def translate(batches: Iterator[pd.Series]) -> Iterator[pd.Series]:
    model = load_expensive_model()       # loaded ONCE per batch iterator, not per row
    for batch in batches:
        yield model.predict(batch)
```
If a question says *"the UDF reloads the model on every call and it's killing performance,"* the fix is this `Iterator[pd.Series] -> Iterator[pd.Series]` pattern.

### Grouped map — `applyInPandas` / `mapInPandas`

For running **pandas logic per group / per partition**, distributed across the cluster:

- **`applyInPandas`** (on `GroupedData`) — split-apply-combine. Each **group** arrives as a full local pandas DataFrame; you return a pandas DataFrame. Good for complex, group-specific logic that's awkward in native Spark. ⚠️ loads the **entire group into memory** — risky for very large groups.
  ```python
  df.groupBy("key").applyInPandas(my_func, schema=result_schema)
  ```
- **`mapInPandas`** (on `DataFrame`) — applies a function to an **iterator of pandas DataFrames**, each representing a batch of a partition. Good for flexible row processing without an explicit group-by.

---

## The performance hierarchy — the decision rule that ties it together

**Fastest → slowest for custom logic:**

1. **Native Spark SQL functions** (`F.col`, `F.when`, built-ins) — no Python at all, runs fully in the JVM. **Always prefer these when one exists.**
2. **Pandas UDFs** — batched via Arrow; Python involved but efficient.
3. **Regular Python UDFs** — row-by-row serialization; slowest.

> **Exam instinct:** before reaching for *any* UDF, ask "does a built-in Spark function already do this?" A pandas UDF fixes the *row-by-row* problem of a regular UDF — but it still loses to a native function.

---

## 60-second self-check (cover the right column)

| Prompt | Answer |
|---|---|
| Why Pandas API on Spark? | pandas syntax + Spark scale, minimal rewrite |
| What was it called before? | Koalas (merged into Spark 3.2+) |
| Risk of `toPandas()`? | collects all data to the **driver** → OOM |
| Arrow config string? | `spark.sql.execution.arrow.pyspark.enabled = true` |
| Why is a regular Python UDF slow? | row-by-row JVM↔Python serialization |
| How does Spark choose a pandas UDF's mode? | reads the **type hint** |
| Standard pandas UDF signature? | `pd.Series -> pd.Series` |
| Fix for "model reloaded every call"? | `Iterator[pd.Series] -> Iterator[pd.Series]` |
| Run pandas logic per group in parallel? | `applyInPandas` (or `mapInPandas` per partition) |
| Fastest option overall? | native Spark SQL function, then pandas UDF, then Python UDF |

---

## Sources
- Databricks — *pandas user-defined functions* (`docs.databricks.com/aws/en/udf/pandas`)
- Databricks — *pandas_udf* API reference (`docs.databricks.com/aws/en/pyspark/reference/functions/pandas_udf`)
- PySpark — *Pandas API on Spark* overview (`api-docs.databricks.com/python/pyspark/latest/pyspark.pandas`)

*Exam version note: the current exam targets Spark 3.5+/4.0-era APIs. Method names above (`pandas_api()`, `to_spark()`, `applyInPandas`, `mapInPandas`) reflect current Databricks docs; older material may reference `to_pandas_on_spark()` or the deprecated `GROUPED_MAP`/`SCALAR` functionType style — same concepts, older syntax.*