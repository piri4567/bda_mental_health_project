# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Bonus — Spark Structured Streaming: scoring posts as they arrive
# MAGIC **Business question.** A wellbeing team cannot read a daily report about yesterday's distress; it needs **alerts while the conversation is happening**.
# MAGIC In notebooks 01–03 we processed *files* (batch). Here we show that the **same code and the same trained model** can score a *continuous feed* — Spark's *Structured Streaming* treats a stream as a table that keeps growing.
# MAGIC
# MAGIC **What is reused (and why it matters)**
# MAGIC * `clean_posts` from `GU_utils.py` — identical text preparation for training data and live data (no "training/serving skew");
# MAGIC * the **saved MLlib pipeline** from notebook 02 — `PipelineModel.transform` works on a streaming DataFrame exactly as on a static one.
# MAGIC
# MAGIC **What is new**
# MAGIC 1. a *stateless* query that scores every incoming post and stores it;
# MAGIC 2. a *stateful* query that keeps running **counts per 10-minute window** of the feed;
# MAGIC 3. throughput statistics (the "velocity" in the 4 V's).
# MAGIC
# MAGIC > **How the live feed is simulated.** The course data is a static file, so we replay the **held-out posts** (never seen during training) as small files dropped into an input folder, one file per micro-batch,
# MAGIC > with *simulated* event timestamps. In production the source would be Kafka/Event Hubs/Kinesis; only the `readStream` line changes. The streaming job is started with `trigger(availableNow=True)`:
# MAGIC > it processes everything that has arrived, in micro-batches, then stops — which is the portable mode for Databricks Free Edition (serverless).

# COMMAND ----------

import os, warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import pyspark.sql.functions as F
from pyspark.sql import SparkSession, Window
from pyspark.sql.types import *

# ---- Environment switch: the same notebook runs on Databricks (Free Edition) or locally ----
ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ
if ON_DATABRICKS:
    BASE = "/Volumes/workspace/default/bda_project"      # <- upload the CSVs to this Volume
    MH_CSV = f"{BASE}/mental_health.csv"
    TW_CSV = f"{BASE}/twitter_graph.csv"
    OUT    = f"{BASE}/outputs"
else:
    BASE = "/home/claude/work/data/Text Mining on Mental Health"
    MH_CSV = f"{BASE}/mental_health.csv"
    TW_CSV = f"{BASE}/twitter_graph.csv"
    OUT    = "/home/claude/work/out"
    spark = (SparkSession.builder.master("local[2]").appName("BDA_project")
             .config("spark.driver.memory", "2g").config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR") if not ON_DATABRICKS else None

# ---- Plot style (dark, NOVA IMS accent colours) ----
GREEN, BLUE, GREY = "#0ee071", "#3777FF", "#8a8f98"
plt.rcParams.update({"figure.facecolor": "#111317", "axes.facecolor": "#111317", "axes.edgecolor": GREY,
    "axes.labelcolor": "white", "xtick.color": "white", "ytick.color": "white", "text.color": "white",
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
print("Spark", spark.version, "| on Databricks:", ON_DATABRICKS)

# COMMAND ----------

import shutil, time
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from GU_utils import clean_posts, LABELS, DISTRESS

model = PipelineModel.load(f"{OUT}/emotion_model")
IN_DIR, SCORED, WINDOWS = f"{OUT}/stream_in", f"{OUT}/stream_scored", f"{OUT}/stream_window_counts"
CKPT_A, CKPT_B = f"{OUT}/_ckpt_scored", f"{OUT}/_ckpt_windows"
for d in (IN_DIR, SCORED, WINDOWS, CKPT_A, CKPT_B):       # start clean so the notebook can be re-run
    shutil.rmtree(d, ignore_errors=True)
os.makedirs(IN_DIR, exist_ok=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Simulate the live feed
# MAGIC 2,400 held-out posts are cut into **12 files of 200 posts**; each file spans a 5-minute slice of *simulated* time starting 2026-12-01 09:00.

# COMMAND ----------

N_BATCHES, PER_BATCH = 12, 200
feed = (spark.read.parquet(f"{OUT}/test_posts").orderBy(F.rand(seed=11)).limit(N_BATCHES * PER_BATCH)
        .toPandas().reset_index(drop=True))
rng = pd.Series(range(len(feed)))
batch_id = rng // PER_BATCH
within = (rng % PER_BATCH) * (300 / PER_BATCH)                                    # seconds inside the 5-minute slice
feed["event_time"] = (pd.Timestamp("2026-12-01 09:00:00") + pd.to_timedelta(batch_id * 300 + within, unit="s")).dt.strftime("%Y-%m-%d %H:%M:%S")
for b in range(N_BATCHES):
    feed[batch_id == b].to_json(f"{IN_DIR}/batch_{b:02d}.json", orient="records", lines=True)
print(len(os.listdir(IN_DIR)), "files in the input folder |", len(feed), "posts | simulated period:", feed.event_time.min(), "->", feed.event_time.max())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Query A — score every incoming post (stateless)
# MAGIC `readStream` + `maxFilesPerTrigger=1` makes each file one micro-batch. For each post we compute the predicted emotion and a **distress probability** =
# MAGIC P(Anxiety) + P(Depression) + P(Sadness), taken from the model's probability vector.

# COMMAND ----------

post_schema = StructType([StructField("ID", IntegerType()), StructField("Text", StringType()),
                          StructField("Emotion", StringType()), StructField("event_time", StringType())])

stream = (spark.readStream.schema(post_schema).option("maxFilesPerTrigger", 1).json(IN_DIR)
          .withColumn("event_time", F.to_timestamp("event_time")))

p = vector_to_array(F.col("probability"))
dist_idx = [LABELS.index(l) for l in DISTRESS]
scored = (model.transform(clean_posts(stream))                      # <- same cleaning + same saved model as in batch
          .withColumn("pred_label", F.element_at(F.array(*[F.lit(l) for l in LABELS]), (F.col("prediction") + 1).cast("int")))
          .withColumn("distress_prob", sum(p[i] for i in dist_idx))
          .select("ID", "event_time", "Emotion", "pred_label", "distress_prob", "n_words"))
print("is streaming DataFrame:", scored.isStreaming)

query_a = (scored.writeStream.format("parquet").option("path", SCORED).option("checkpointLocation", CKPT_A)
           .outputMode("append").trigger(availableNow=True).start())
query_a.awaitTermination()
print("query A finished | micro-batches processed:", len(query_a.recentProgress))

# COMMAND ----------

# Velocity: what did Spark report for each micro-batch?
prog = pd.DataFrame([
    {
        "batch": q["batchId"],
        "rows": q["numInputRows"],
        "rows/sec processed": round(q["processedRowsPerSecond"], 1)
            if q.get("processedRowsPerSecond") is not None else 0,
        "batch duration (s)": round(q["batchDuration"] / 1000, 2)
            if q.get("batchDuration") is not None else 0
    }
    for q in query_a.recentProgress
])

display(prog)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Query B — stateful windowed counts
# MAGIC A **stateful** query remembers information between micro-batches. Here Spark keeps, for every 10-minute event-time window, how many posts of each predicted emotion it has seen so far.
# MAGIC We use `foreachBatch` to write the *complete* current table after every micro-batch (what a live dashboard would read).
# MAGIC In production we would add `withWatermark("event_time", "15 minutes")` so Spark can discard old state and accept late data only up to a limit.

# COMMAND ----------

windowed = (scored.groupBy(F.window("event_time", "10 minutes"), "pred_label").count())

def publish(batch_df, batch_id):
    (batch_df.select(F.col("window.start").alias("window_start"), "pred_label", "count")
             .write.mode("overwrite").parquet(WINDOWS))

query_b = (windowed.writeStream.outputMode("complete").foreachBatch(publish)
           .option("checkpointLocation", CKPT_B).trigger(availableNow=True).start())
query_b.awaitTermination()
print("query B finished")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Results

# COMMAND ----------

res = spark.read.parquet(SCORED)
print("posts scored by the stream:", res.count())
acc = res.agg(F.avg((F.col("Emotion") == F.col("pred_label")).cast("double"))).first()[0]
print(f"accuracy of the streamed predictions vs. the true labels: {acc:.3f}   (batch test accuracy was 0.941 -> same model, same behaviour)")

ALERT = 0.9
alerts = res.filter(F.col("distress_prob") >= ALERT)
n_alert = alerts.count()
true_distress = alerts.filter(F.col("Emotion").isin(*DISTRESS)).count()
print(f"alerts (distress probability >= {ALERT:.0%}): {n_alert} | of which truly distress posts: {true_distress} ({true_distress/n_alert:.1%})")
alerts.orderBy(F.desc("distress_prob")).select("event_time", "Emotion", "pred_label", F.round("distress_prob", 3).alias("distress_prob")).show(8)

# COMMAND ----------

w = spark.read.parquet(WINDOWS).toPandas().pivot_table(index="window_start", columns="pred_label", values="count", fill_value=0).reindex(columns=LABELS, fill_value=0)
colors = {"Anger": "#ff5b3a", "Anxiety": "#ffb347", "Depression": "#8e5bff", "Neutral": GREY, "Positive": GREEN, "Sadness": BLUE}
w.index = [t.strftime("%H:%M") for t in w.index]                       # text labels -> evenly spaced, wide bars
ax = w.plot(kind="bar", stacked=True, figsize=(9, 3.8), color=[colors[c] for c in w.columns], width=.7)
ax.tick_params(axis="x", rotation=0); ax.set_xlabel("10-minute window (simulated clock)"); ax.set_ylabel("posts")
ax.set_title("Live feed: predicted emotion per 10-minute window")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9); plt.tight_layout(); plt.show()
share = (w[DISTRESS].sum(axis=1) / w.sum(axis=1)).round(3)
print("distress share per window:", share.round(3).to_dict())

# COMMAND ----------

# MAGIC %md
# MAGIC > **What the client sees.** A dashboard-ready table updating after each micro-batch and a stream of high-confidence distress alerts — produced by the *same* pipeline that was trained in batch.
# MAGIC > The simulated timestamps are random, so the distress share is flat; on a real feed this chart is where a **spike** (e.g. after a news event) would become visible within minutes.
# MAGIC
# MAGIC ## Why Spark for the streaming part
# MAGIC | 4 V | Streaming relevance |
# MAGIC |---|---|
# MAGIC | **Velocity** | micro-batch engine processes posts continuously; throughput table above |
# MAGIC | **Volume** | state and scoring are distributed — more partitions/cores, same code |
# MAGIC | **Variety** | one engine for JSON events, a trained ML pipeline and windowed SQL |
# MAGIC | **Veracity** | identical cleaning code in training and serving avoids silent skew |
# MAGIC
# MAGIC ### Limitations / honesty notes
# MAGIC * The feed is a replay of held-out data with simulated timestamps, not a real live source.
# MAGIC * `availableNow` is a "process what's there and stop" trigger; a continuously running job would use a processing-time trigger on a classic cluster.
# MAGIC * Alert quality (≈99% precision at the 90% threshold) inherits the caveats from notebook 02 (labels in this dataset often contain the emotion word itself).