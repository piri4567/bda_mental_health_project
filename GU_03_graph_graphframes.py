# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Graph analytics with GraphFrames — who matters in the conversation network?
# MAGIC **Business question.** If the client wants a distress-support message to travel far, *whom should it reach first?* Raw follower counts are the obvious answer.
# MAGIC Graph analytics lets us test whether **position in the interaction network** tells a different story.
# MAGIC
# MAGIC **Why GraphFrames / Spark.** Graph algorithms are iterative: every round, each account exchanges information with all its neighbours. On a single machine this explodes with
# MAGIC size; in Spark the vertices and edges are ordinary distributed DataFrames, so the **same** relational tools (joins, aggregations, SQL) work on the graph and the algorithms scale out.
# MAGIC
# MAGIC | Question | Graph tool |
# MAGIC |---|---|
# MAGIC | Who receives / sends the most interaction? | degrees |
# MAGIC | Who is *important* because important accounts talk to them? | **PageRank** |
# MAGIC | Is it one network or many isolated groups? | **connected components** |
# MAGIC | Are interactions conversations or one-way broadcasts? | **motif finding** (reciprocal pairs) |
# MAGIC | Which communities exist? | **label propagation** |
# MAGIC
# MAGIC > **Engine transparency.** Each algorithm first tries the native **GraphFrames** implementation. If it is unavailable in the current environment (e.g. the GraphFrames JAR is not
# MAGIC > attached, or a limitation of the compute type), the notebook falls back to an *equivalent DataFrame implementation* and **prints which engine produced the result**.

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

# On Databricks the GraphFrames Python package is installed on demand (no-op if already present).
try:
    import graphframes
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "graphframes-py"], check=False)

# COMMAND ----------

import re

vertices = spark.read.parquet(f"{OUT}/graph_vertices")
edges    = spark.read.parquet(f"{OUT}/graph_edges")        # src, dst, weight, n_conversations, first/last_interaction
print("vertices:", vertices.count(), "| edges:", edges.count())

# Is GraphFrames usable here? (the library must be installed AND its JVM part attached)
try:
    from graphframes import GraphFrame
    g = GraphFrame(vertices, edges)
    g.inDegrees.limit(1).collect()                          # forces a real call into the GraphFrames backend
    GF_OK = True
except Exception as ex:
    GF_OK = False
    print("GraphFrames backend not available ->", type(ex).__name__)
print("GraphFrames available:", GF_OK)

def _materialise(df, name):
    """GraphFrames plans are LAZY: an unsupported algorithm only fails when the result is first used.
    Writing the result to Parquet forces execution right here (so failures are caught) and cuts the query plan."""
    safe_name = re.sub(r"\W+", "_", name)
    path = f"{OUT}/_gf_{safe_name}"
    df.write.mode("overwrite").parquet(path)
    return spark.read.parquet(path)

def run(name, gf_fn, fallback_fn):
    """Run an algorithm on GraphFrames if it really works here, otherwise on the equivalent DataFrame code; always report the engine."""
    if GF_OK and gf_fn is not None:
        try:
            out = gf_fn()
            out = tuple(_materialise(o, f"{name}_{k}") for k, o in enumerate(out)) if isinstance(out, tuple) else _materialise(out, name)
            print(f"[{name}] engine: GraphFrames"); return out
        except Exception as ex:
            print(f"[{name}] GraphFrames failed when executed ({type(ex).__name__}: {str(ex)[:80]}...) -> using DataFrame fallback")
    if fallback_fn is None:
        print(f"[{name}] skipped: requires GraphFrames"); return None
    out = fallback_fn(); print(f"[{name}] engine: DataFrame fallback"); return out

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Graph model
# MAGIC * **Vertex** = Twitter account (id, followers, following, join date).
# MAGIC * **Directed edge** = "account A interacted with account B", with a **weight** (how many times).
# MAGIC
# MAGIC Built in notebook 01 from the raw log (repeated interactions merged, IDs repaired).

# COMMAND ----------

n_v, n_e = vertices.count(), edges.count()
print(f"average connections per account: {2*n_e/n_v:.2f}")
print(f"graph density: {n_e/(n_v*(n_v-1)):.2e}   (a tiny fraction of all possible links -> a *sparse* graph)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Degrees — who sends and who receives?

# COMMAND ----------

def degrees_df():
    ind  = edges.groupBy("dst").agg(F.count("*").alias("inDegree")).withColumnRenamed("dst", "id")
    outd = edges.groupBy("src").agg(F.count("*").alias("outDegree")).withColumnRenamed("src", "id")
    return ind, outd

ind, outd = run("degrees", lambda: (g.inDegrees, g.outDegrees), degrees_df)
deg = (vertices.select("id", "followers", "followed")
       .join(ind, "id", "left").join(outd, "id", "left").fillna(0, ["inDegree", "outDegree"]))
print("Top receivers (in-degree):"); deg.orderBy(F.desc("inDegree")).show(8)
print("Top senders (out-degree):");  deg.orderBy(F.desc("outDegree")).show(8)

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 1 – attention is one-sided.** The most-contacted accounts receive interactions from up to ~2,000 different accounts, yet send almost nothing back (most have an out-degree of 0–9).
# MAGIC > By contrast the busiest *senders* reach only ~100–150 accounts. This is a hub-and-spoke network: a few large accounts attract the conversation and the crowd talks *to* them, not with each other.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · PageRank — influence from the network's point of view
# MAGIC PageRank gives a high score to accounts that are interacted with by *other well-connected accounts* — "being talked to by important people makes you important".
# MAGIC It is the classic example of an **iterative** algorithm: 10 rounds over all edges.

# COMMAND ----------

def pagerank_df(reset=0.15, iters=10):
    """Same formulation as GraphFrames/GraphX static PageRank: rank = reset + (1-reset) * sum(rank_u / outdeg_u)."""
    out_deg = edges.groupBy("src").agg(F.count("*").alias("out_deg"))
    e = edges.select("src", "dst").join(out_deg, "src")
    ranks = vertices.select("id").withColumn("pagerank", F.lit(1.0))
    for i in range(iters):
        contrib = (e.join(ranks.withColumnRenamed("id", "src"), "src")
                    .select("dst", (F.col("pagerank") / F.col("out_deg")).alias("c"))
                    .groupBy("dst").agg(F.sum("c").alias("s")))
        ranks = (vertices.select("id").join(contrib, vertices.id == contrib.dst, "left")
                 .select("id", (F.lit(reset) + (1 - reset) * F.coalesce("s", F.lit(0.0))).alias("pagerank")))
        tmp = f"{OUT}/_pr_{i % 2}"                                   # materialise: keeps the query plan short between iterations
        ranks.write.mode("overwrite").parquet(tmp); ranks = spark.read.parquet(tmp)
    return ranks

pr = run("pagerank", lambda: g.pageRank(resetProbability=0.15, maxIter=10).vertices.select("id", "pagerank"), pagerank_df)
pr_tbl = deg.join(pr, "id")
pr_tbl.orderBy(F.desc("pagerank")).select("id", "pagerank", "inDegree", "followers").show(10)

# COMMAND ----------

# Does PageRank just re-discover follower counts? Compare three "top 100" lists.
prof = pr_tbl.filter(F.col("followers").isNotNull())
top = lambda c: set(r["id"] for r in prof.orderBy(F.desc(c)).limit(100).select("id").collect())
by_pr, by_fol, by_in = top("pagerank"), top("followers"), top("inDegree")
print(f"top-100 overlap  PageRank vs followers : {len(by_pr & by_fol)}")
print(f"top-100 overlap  PageRank vs in-degree : {len(by_pr & by_in)}")
print(f"top-100 overlap  followers vs in-degree: {len(by_fol & by_in)}")
corr = prof.agg(F.corr(F.log1p("followers"), F.log1p("pagerank")).alias("r")).first()["r"]
print(f"correlation between log(followers) and log(PageRank): {corr:.2f}")

s = (prof.sample(0.15, seed=1).select(F.log10(F.col("followers") + 1).alias("f"), F.log10("pagerank").alias("p")).toPandas())
fig, ax = plt.subplots(figsize=(6.4, 4)); ax.scatter(s.f, s.p, s=2, alpha=.25, color=BLUE)
ax.set_xlabel("followers (log10)"); ax.set_ylabel("PageRank (log10)"); ax.set_title("Follower count vs. network influence")
plt.tight_layout(); plt.show()

# COMMAND ----------

# Who are the most central accounts? (IDs shortened for readability)
top15 = pr_tbl.orderBy(F.desc("pagerank")).limit(15).toPandas()
top15["label"] = "…" + top15["id"].astype(str).str[-6:]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(top15["label"][::-1], top15["pagerank"][::-1], color=GREEN)
ax.set_title("Top 15 accounts by PageRank"); ax.set_xlabel("PageRank score")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **What the hub-and-spoke structure looks like.** Below: the account with the highest PageRank (green) and a *sample of 60* of its interactions. The real hub has far more connections;
# MAGIC the sample only keeps the picture readable.

# COMMAND ----------

import networkx as nx
hub = int(top15["id"].iloc[0])
ego = edges.filter((F.col("src") == hub) | (F.col("dst") == hub)).limit(60).toPandas()
G = nx.from_pandas_edgelist(ego, "src", "dst", create_using=nx.DiGraph)
node_sizes  = [700 if n == hub else 40 for n in G.nodes]
node_colors = [GREEN if n == hub else BLUE for n in G.nodes]
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw_networkx(G, pos=nx.spring_layout(G, seed=3), node_size=node_sizes, node_color=node_colors,
                 with_labels=False, edge_color=GREY, arrows=False, ax=ax)
ax.set_title("Sample of the interactions around the top hub"); ax.axis("off"); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 2 – followers are not influence.** Only **8 of the top 100** accounts by followers are also in the top 100 by PageRank (correlation between the two on a log scale is just 0.31),
# MAGIC > while PageRank and raw in-degree agree on 67. Some accounts get few interactions (e.g. 14 or 29) but from very central accounts, which lifts them into the top 10 by PageRank.
# MAGIC > A campaign planned from follower counts alone would miss them.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Connected components — one network or many?
# MAGIC Two accounts are in the same component if a chain of interactions (ignoring direction) links them.

# COMMAND ----------

def components_df(max_iter=40):
    und = edges.select("src", "dst").union(edges.select(F.col("dst").alias("src"), F.col("src").alias("dst"))).distinct()
    labels = vertices.select("id", F.col("id").alias("component"))
    for i in range(max_iter):
        nb_min = (und.join(labels.withColumnRenamed("id", "src").withColumnRenamed("component", "c"), "src")
                     .groupBy("dst").agg(F.min("c").alias("m")))
        new = (labels.join(nb_min, labels.id == nb_min.dst, "left")
                     .select("id", F.least("component", F.coalesce("m", "component")).alias("component")))
        tmp = f"{OUT}/_cc_{i % 2}"; new.write.mode("overwrite").parquet(tmp); new = spark.read.parquet(tmp)
        changed = new.join(labels.withColumnRenamed("component", "old"), "id").filter("component != old").count()
        labels = new
        if changed == 0: print(f"converged after {i+1} rounds"); break
    return labels

def components_gf():
    try: spark.sparkContext.setCheckpointDir(f"{OUT}/_checkpoints")      # needed by the default GraphFrames algorithm
    except Exception: pass
    return g.connectedComponents()

cc = run("connectedComponents", components_gf, components_df)
sizes = cc.groupBy("component").count().orderBy(F.desc("count"))
sz = sizes.toPandas()
print(f"components: {len(sz):,} | largest: {sz['count'].iloc[0]:,} accounts ({sz['count'].iloc[0]/n_v:.1%} of all)")
print("size distribution of the other components:"); print(sz['count'].iloc[1:].describe().round(1).to_string())

# COMMAND ----------

other = sz["count"].iloc[1:]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].bar(["giant component", "all other components"], [sz["count"].iloc[0], other.sum()], color=[GREEN, BLUE])
ax[0].set_title("Accounts in the giant component vs. the rest")
ax[1].hist(other, bins=range(2, 15), color=BLUE); ax[1].set_yscale("log")
ax[1].set_title("Size of the small islands"); ax[1].set_xlabel("accounts per component"); ax[1].set_ylabel("number of components (log)")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 3 – a giant core plus many tiny islands.** About **62%** of all accounts sit in one giant component; the other ~41,000 components are tiny (median size 2, i.e. a single pair).
# MAGIC > A message injected into the core can reach most of the network, but the islands need a different route.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Motif finding — conversations or broadcasts?
# MAGIC A *motif* is a small pattern searched in the graph. Here: **A → B and B → A** (a reciprocated interaction), the footprint of a real two-way conversation.

# COMMAND ----------

def reciprocal_df():
    e1, e2 = edges.alias("a"), edges.alias("b")
    return e1.join(e2, (F.col("a.src") == F.col("b.dst")) & (F.col("a.dst") == F.col("b.src"))).select(F.col("a.src").alias("a"), F.col("a.dst").alias("b"))

recip = run("motif A<->B", lambda: g.find("(a)-[e1]->(b); (b)-[e2]->(a)").select(F.col("a.id").alias("a"), F.col("b.id").alias("b")), reciprocal_df)
n_recip_edges = recip.count()                       # every mutual pair appears in both directions
print(f"edges that are reciprocated: {n_recip_edges:,} of {n_e:,}  ->  {n_recip_edges / n_e:.1%}")

# COMMAND ----------

fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.bar(["one-way", "reciprocated"], [n_e - n_recip_edges, n_recip_edges], color=[BLUE, GREEN])
ax.set_title("Interactions that receive a reply"); ax.set_ylabel("edges")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 4 – this network is mostly broadcast, not dialogue.** Only **3.5%** of interactions are answered by a reverse interaction.
# MAGIC > Support campaigns that rely on "conversation" dynamics will therefore behave differently here than in a friend network; one-to-many reach (PageRank hubs) matters more.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6 · Communities (Label Propagation) — GraphFrames only
# MAGIC Label propagation lets each account repeatedly adopt the most common community label among its neighbours, so densely connected groups converge to one label.
# MAGIC It is a native GraphFrames algorithm; there is no cheap DataFrame equivalent, so it is skipped when GraphFrames is unavailable.

# COMMAND ----------

lpa = run("labelPropagation", lambda: g.labelPropagation(maxIter=5).select("id", F.col("label").alias("community")), None)
if lpa is not None:
    comm = (lpa.join(pr_tbl.select("id", "pagerank", "followers"), "id").groupBy("community")
            .agg(F.count("*").alias("accounts"), F.avg("followers").alias("avg_followers"), F.max("pagerank").alias("max_pagerank"))
            .orderBy(F.desc("accounts")))
    comm.show(10)
    c = comm.limit(10).toPandas()
    fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar(range(len(c)), c["accounts"], color=BLUE)
    ax.set_title("Ten largest communities (accounts)"); ax.set_xlabel("community rank"); ax.set_ylabel("accounts")
    plt.tight_layout(); plt.show()
    tri = run("triangleCount", lambda: g.triangleCount().select("id", "count"), None)
    if tri is not None:
        print("accounts that sit in at least one triangle (tight 3-account groups):", tri.filter("count > 0").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7 · Prototype tool — outreach shortlist
# MAGIC Combining the structural results into one table a community team can act on: **high PageRank, genuine profile, not a super-sender**.

# COMMAND ----------

sender_cut = deg.approxQuantile("outDegree", [0.999], 0.001)[0]
shortlist = (pr_tbl.filter(F.col("followers").isNotNull() & (F.col("outDegree") <= sender_cut))
             .join(cc.withColumnRenamed("component", "comp"), "id")
             .orderBy(F.desc("pagerank"))
             .select("id", F.round("pagerank", 2).alias("pagerank"), "inDegree", "outDegree", "followers", "comp").limit(15))
shortlist.show()
shortlist.write.mode("overwrite").parquet(f"{OUT}/outreach_shortlist")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8 · How this connects to the text model (design for production)
# MAGIC The two datasets in this course project do not share account identifiers, so we **cannot** join them here and we do not pretend to. In a real deployment the integration is a single Spark join:
# MAGIC
# MAGIC 1. notebook 02's saved pipeline scores every post → an *average distress probability per account*;
# MAGIC 2. that becomes a **vertex attribute** next to followers and PageRank;
# MAGIC 3. the shortlist then answers: *"which influential accounts are surrounded by distressed conversations?"* — and PageRank can be re-run **weighted** by that score.
# MAGIC
# MAGIC That is the managerial value of using **one engine** for text, tables and graphs.
# MAGIC
# MAGIC ### Summary
# MAGIC * Graph built from 548k raw interactions → **332k weighted edges / 292k accounts**; all algorithms run as distributed jobs.
# MAGIC * Influence ≠ followers; the network is a giant core plus islands; interactions are mostly one-way.
# MAGIC * Output: an actionable outreach shortlist stored as Parquet.