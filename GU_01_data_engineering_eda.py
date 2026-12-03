# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Data Engineering & Exploration — Social-media wellbeing monitor
# MAGIC **BigDataCompany · prototype for a social-media wellbeing client · Topic 1: Text Mining on Mental Health**
# MAGIC
# MAGIC **Business question.** The client runs a social platform and wants to (1) detect posts that express emotional distress and
# MAGIC (2) understand *who* spreads and receives attention in the network, so that support resources can be targeted.
# MAGIC This needs two kinds of data: **text** (`mental_health.csv`, ~43k labelled posts) and **relationships** (`twitter_graph.csv`, ~550k interactions).
# MAGIC
# MAGIC **This notebook** covers the *data engineering* stage of the Spark pipeline:
# MAGIC
# MAGIC | Step | What we do | Spark feature |
# MAGIC |---|---|---|
# MAGIC | 1 | Load with explicit schemas | `DataFrameReader`, `StructType` |
# MAGIC | 2 | Clean & standardise the text | column functions, regex, window functions |
# MAGIC | 3 | Repair and model the graph data (IDs, duplicates, missing attributes) | casts, `groupBy`, `max_by` |
# MAGIC | 4 | Explore with SparkSQL | temp views, window functions |
# MAGIC | 5 | Persist curated tables (Parquet) for the next notebooks | columnar storage |
# MAGIC
# MAGIC Notebook map: **01** (this) → **02** MLlib text classification → **03** GraphFrames network analysis → **04** Structured Streaming (bonus).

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

# MAGIC %md
# MAGIC ## 1 · Text data — load, validate, clean
# MAGIC We pass an **explicit schema** instead of `inferSchema`: it avoids an extra pass over the file and guarantees stable types.
# MAGIC `multiLine=True` is needed because some long posts contain line breaks inside quoted fields.

# COMMAND ----------

mh_schema = StructType([
    StructField("ID", IntegerType()), StructField("Text", StringType()), StructField("Emotion", StringType())])

mh_raw = (spark.read.csv(MH_CSV, header=True, schema=mh_schema, multiLine=True, escape='"'))
print("rows:", mh_raw.count())
mh_raw.printSchema()
mh_raw.show(5, truncate=80)

# COMMAND ----------

# Data-quality profile in a single pass: nulls, empty strings, duplicates, unexpected labels
VALID = ["Positive", "Neutral", "Anger", "Depression", "Sadness", "Anxiety"]
profile = mh_raw.agg(
    F.count("*").alias("rows"),
    F.sum(F.col("Text").isNull().cast("int")).alias("null_text"),
    F.sum((F.trim("Text") == "").cast("int")).alias("empty_text"),
    F.sum((~F.col("Emotion").isin(VALID)).cast("int")).alias("invalid_label"),
    F.countDistinct("ID").alias("distinct_ids"),
    F.countDistinct("Text").alias("distinct_texts"))
profile.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Cleaning decisions** (kept in one reusable function so the *same* logic is applied to batch data here and to streaming data in notebook 04):
# MAGIC
# MAGIC * lower-case, strip URLs, keep letters and apostrophes only (digits/punctuation add noise for emotion detection),
# MAGIC * collapse whitespace, drop empty posts and exact duplicate texts,
# MAGIC * derive helper features: `n_chars`, `n_words`, and two label groupings used later (`valence`, `distress_signal`).

# COMMAND ----------

from GU_utils import clean_posts          # shared module: see GU_utils.py (same function is reused for streaming in notebook 04)

mh = (clean_posts(mh_raw)
      .filter(F.col("Emotion").isin(VALID) & (F.col("n_chars") > 0))
      .dropDuplicates(["text_clean"])
      .withColumn("valence", F.when(F.col("Emotion") == "Positive", "positive")
                              .when(F.col("Emotion") == "Neutral", "neutral").otherwise("negative"))
      .withColumn("distress_signal", F.col("Emotion").isin("Depression", "Anxiety", "Sadness"))
      .select("ID", "Text", "text_clean", "Emotion", "valence", "distress_signal", "n_chars", "n_words"))

print("rows after cleaning:", mh.count())
mh.show(5, truncate=70)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Exploring the text with SparkSQL
# MAGIC We register the curated DataFrame as a view and use plain SQL — the same engine, the same optimiser, a different front-end for analysts.

# COMMAND ----------

mh.createOrReplaceTempView("posts")

class_dist = spark.sql("""
    SELECT Emotion, COUNT(*) AS posts,
           ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct,
           ROUND(AVG(n_words), 1)                       AS avg_words,
           CAST(percentile_approx(n_words, 0.5) AS INT) AS median_words,
           CAST(percentile_approx(n_words, 0.95) AS INT) AS p95_words
    FROM posts GROUP BY Emotion ORDER BY posts DESC""")
class_dist.show()

# COMMAND ----------

pdf = class_dist.toPandas()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].barh(pdf.Emotion[::-1], pdf.posts[::-1], color=GREEN); ax[0].set_title("Posts per emotion")
ax[1].barh(pdf.Emotion[::-1], pdf.median_words[::-1], color=BLUE); ax[1].set_title("Median words per post")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 1 – the classes are not written in the same "voice".** *Depression* posts are far longer than every other class (see median words).
# MAGIC > This looks like a data-source effect (long forum-style posts vs. short tweets). It is useful for a classifier, but it is also a **risk**: a model could learn
# MAGIC > "long = depression". In notebook 02 we therefore also test the model on *short posts only*.

# COMMAND ----------

# Which words characterise each emotion? Tokenise -> remove stop-words -> count -> rank inside each class (window function)
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover
tok = RegexTokenizer(inputCol="text_clean", outputCol="tokens", pattern="\\s+", minTokenLength=3)
rem = StopWordsRemover(inputCol="tokens", outputCol="words")
words = rem.transform(tok.transform(mh)).select("Emotion", F.explode("words").alias("word"))

w = Window.partitionBy("Emotion").orderBy(F.desc("n"))
top_words = (words.groupBy("Emotion", "word").agg(F.count("*").alias("n"))
             .withColumn("rank", F.row_number().over(w)).filter("rank <= 8"))
(top_words.groupBy("Emotion").agg(F.concat_ws(", ", F.collect_list("word")).alias("top_words"))
          .orderBy("Emotion").show(truncate=False))

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 2.** Raw word counts are dominated by generic words ("feel", "like", "just"), which is why notebook 02 uses **TF-IDF** (down-weights words that appear everywhere)
# MAGIC > instead of raw counts.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Network data — load, diagnose and repair
# MAGIC Each row of `twitter_graph.csv` is a **directed interaction** `Source → Destination` with attributes of both accounts.
# MAGIC We load every column as a string first, because a quick inspection shows the account IDs are **not clean integers**.

# COMMAND ----------

tw_raw = spark.read.csv(TW_CSV, header=True, inferSchema=False)
tw_raw = tw_raw.toDF(*[c.strip().lower().replace(" (utc)", "").replace(" ", "_") for c in tw_raw.columns])
print("rows:", tw_raw.count()); print(tw_raw.columns)
tw_raw.select("source", "destination", "relationship_date", "source_followers").show(5, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC **Data-quality finding.** `source` values appear in scientific notation (e.g. `1.60741898676075e+18`) while `destination` holds full integers.
# MAGIC The IDs were evidently pushed through floating point upstream, so very large IDs (> 2^53 ≈ 9.0e15) lost precision.
# MAGIC If we simply joined the two columns as text, the same account would appear as **two different nodes** and the graph would be fragmented.
# MAGIC
# MAGIC *Fix:* parse both columns as `double` → `long`. The same rounding is then applied on both sides, so identical accounts get identical keys.
# MAGIC We measure how well this works instead of assuming it.

# COMMAND ----------

TWO53 = float(2**53)
def to_node_id(c):
    return F.col(c).cast("double").cast("long")

tw = (tw_raw
      .withColumn("src", to_node_id("source")).withColumn("dst", to_node_id("destination"))
      .withColumn("rel_ts", F.to_timestamp("relationship_date"))
      .withColumn("src_joined", F.to_timestamp("source_joined_date"))
      .withColumn("dst_joined", F.to_timestamp("destination_joined_date"))
      .withColumn("src_followers", F.col("source_followers").cast("double").cast("long"))
      .withColumn("src_followed",  F.col("source_followed").cast("double").cast("long"))
      .withColumn("dst_followers", F.col("destination_followers").cast("double").cast("long"))
      .withColumn("dst_followed",  F.col("destination_followed").cast("double").cast("long"))
      .withColumn("src_verified", F.col("source_verified") == "True")
      .withColumn("dst_verified", F.col("destination_verified") == "True")
      .select("src", "dst", "conversation_id", "rel_ts", "src_joined", "src_followers", "src_followed", "src_verified",
              "dst_joined", "dst_followers", "dst_followed", "dst_verified"))

# Quality report: nulls per column + how many IDs exceed double precision
null_report = tw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in tw.columns])
null_report.show(vertical=True)
big_ids = tw.agg(F.avg((F.col("src") > TWO53).cast("double")).alias("share_src_ids_>2^53"),
                 F.avg((F.col("dst") > TWO53).cast("double")).alias("share_dst_ids_>2^53"))
big_ids.show()

# COMMAND ----------

# Does the repair work? Of the large source IDs that ALSO appear as a destination somewhere, how many match exactly?
dst_ids = tw.select(F.col("dst").alias("id")).distinct()
big_src = tw.filter(F.col("src") > TWO53).select(F.col("src").alias("id")).distinct()
matched = big_src.join(dst_ids, "id", "left_semi").count()
total_big = big_src.count()
print(f"distinct large source IDs: {total_big:,} | also present as destination: {matched:,} ({matched/total_big:.0%})")

# COMMAND ----------

# MAGIC %md
# MAGIC About half of the large source IDs re-appear as a destination. The rest simply never *receive* an interaction in this file, so we cannot verify them either way — the check can only
# MAGIC prove the repair works where evidence exists.
# MAGIC
# MAGIC **Limitation (documented, not hidden):** accounts whose IDs exceed 2^53 may collide or fail to match, because the information was already lost in the file we received.
# MAGIC Everything downstream treats the graph as an *approximate* reconstruction, which is acceptable for a prototype but would be fixed at the source in production
# MAGIC (IDs must be stored as strings or 64-bit integers).
# MAGIC
# MAGIC ### 3.1 From interaction log → weighted graph tables
# MAGIC The log has many **repeated interactions** between the same pair of accounts. A graph library wants one row per edge, so we aggregate to a **weighted edge list**
# MAGIC and build a **vertex table** carrying the most recent known profile of each account (`max_by` picks the value at the latest timestamp).

# COMMAND ----------

raw_rows = tw.count()
edges_clean = tw.filter(F.col("src").isNotNull() & F.col("dst").isNotNull() & (F.col("src") != F.col("dst")))

edges = (edges_clean.groupBy("src", "dst")
         .agg(F.count("*").alias("weight"),
              F.countDistinct("conversation_id").alias("n_conversations"),
              F.min("rel_ts").alias("first_interaction"), F.max("rel_ts").alias("last_interaction")))
n_edges = edges.count()
print(f"raw interactions: {raw_rows:,} -> unique directed edges: {n_edges:,} ({raw_rows - n_edges:,} repeats merged)")

# vertex attributes: take them from both roles an account plays (source / destination)
as_src = edges_clean.select(F.col("src").alias("id"), F.col("rel_ts"), F.col("src_joined").alias("joined"),
                            F.col("src_followers").alias("followers"), F.col("src_followed").alias("followed"),
                            F.col("src_verified").alias("verified"))
as_dst = edges_clean.select(F.col("dst").alias("id"), F.col("rel_ts"), F.col("dst_joined").alias("joined"),
                            F.col("dst_followers").alias("followers"), F.col("dst_followed").alias("followed"),
                            F.col("dst_verified").alias("verified"))
vertices = (as_src.unionByName(as_dst).groupBy("id")
            .agg(F.max_by("joined", "rel_ts").alias("joined"),
                 F.max_by("followers", "rel_ts").alias("followers"),
                 F.max_by("followed", "rel_ts").alias("followed"),
                 F.max_by("verified", "rel_ts").alias("verified")))
vertices = vertices.withColumn("has_profile", F.col("followers").isNotNull())
print("vertices:", vertices.count())
vertices.show(5)

# COMMAND ----------

# Sanity check: every edge endpoint must exist in the vertex table (a requirement of GraphFrames)
orphans = (edges.select("src").union(edges.select("dst")).distinct()
           .join(vertices.select(F.col("id").alias("src")), "src", "left_anti").count())
print("edge endpoints missing from vertices:", orphans)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Exploring the network with SparkSQL

# COMMAND ----------

edges.createOrReplaceTempView("edges"); vertices.createOrReplaceTempView("vertices")

spark.sql("""
    SELECT COUNT(*) AS accounts,
           ROUND(100*AVG(CAST(has_profile AS INT)),1)          AS pct_with_profile,
           ROUND(100*AVG(CAST(verified AS INT)),2)             AS pct_verified,
           CAST(percentile_approx(followers, 0.5) AS BIGINT)   AS median_followers,
           CAST(percentile_approx(followers, 0.99) AS BIGINT)  AS p99_followers,
           MAX(followers)                                      AS max_followers
    FROM vertices""").show()

# COMMAND ----------

# Who receives the most distinct interactions? (in-degree)  -> a first hint of influence
spark.sql("""
    SELECT e.dst AS account, COUNT(*) AS in_degree, SUM(e.weight) AS interactions,
           v.followers, v.verified
    FROM edges e LEFT JOIN vertices v ON e.dst = v.id
    GROUP BY e.dst, v.followers, v.verified
    ORDER BY in_degree DESC LIMIT 10""").show()

# COMMAND ----------

# Activity over time: when were the interactions recorded?
daily = (tw.filter(F.col("rel_ts").isNotNull()).groupBy(F.to_date("rel_ts").alias("day")).count().orderBy("day"))
d = daily.toPandas()
print("period:", d.day.min(), "->", d.day.max(), "| busiest day:", d.loc[d["count"].idxmax(), "day"])
recent = d[d.day >= d.day.max() - __import__("datetime").timedelta(days=60)]
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.bar(recent.day, recent["count"], color=BLUE)
ax.set_title("Interactions per day (last 60 days of data)"); plt.tight_layout(); plt.show()
print("share of all interactions in the last 60 days: %.1f%%" % (100*recent['count'].sum()/d['count'].sum()))

# COMMAND ----------

# Heavy-tailed behaviour: a few accounts get most attention (classic big-data skew)
deg = spark.sql("SELECT dst, COUNT(*) AS in_deg FROM edges GROUP BY dst")
dist = deg.groupBy("in_deg").count().orderBy("in_deg").toPandas()
fig, ax = plt.subplots(figsize=(6, 3.8)); ax.loglog(dist.in_deg, dist["count"], ".", color=GREEN)
ax.set_xlabel("in-degree (distinct accounts interacting)"); ax.set_ylabel("number of accounts")
ax.set_title("In-degree distribution (log-log)"); plt.tight_layout(); plt.show()
top1pct = deg.approxQuantile("in_deg", [0.99], 0.001)[0]
share = deg.filter(F.col("in_deg") >= top1pct).agg(F.sum("in_deg")).first()[0] / deg.agg(F.sum("in_deg")).first()[0]
print(f"top 1% of receiving accounts attract {share:.0%} of all edges")

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 3.** Attention is extremely concentrated: ~1% of accounts receive about a third of all edges, and the most-contacted accounts have 1–2 thousand distinct counterparts.
# MAGIC > Also note that `verified` is `False` for *every* account in this extract, so it carries no information and we will not use it as a feature.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Persist curated tables
# MAGIC Parquet is columnar and compressed; later notebooks read only the columns they need. This is the hand-off between pipeline stages.

# COMMAND ----------

(mh.write.mode("overwrite").parquet(f"{OUT}/mental_health_clean"))
(edges.write.mode("overwrite").parquet(f"{OUT}/graph_edges"))
(vertices.write.mode("overwrite").parquet(f"{OUT}/graph_vertices"))
print("saved:", os.listdir(OUT) if not ON_DATABRICKS else "see Volume outputs/")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Summary & hand-off
# MAGIC * Text: **42,477 posts → cleaned, de-duplicated (41 duplicates/empties removed), labelled** (6 emotions + 2 helper groupings). Depression posts are much longer → bias to test in notebook 02.
# MAGIC * Graph: interaction log repaired (ID precision), aggregated to **weighted edges** and a **vertex table**, ready for GraphFrames in notebook 03.
# MAGIC * Why Spark here: the 79 MB graph file and the text corpus fit one laptop *today*, but the pipeline is written declaratively — the identical code scales to a full-platform feed
# MAGIC   (volume), handles mixed text/graph/time-stamped data (variety) and is reused for live data in notebook 04 (velocity).