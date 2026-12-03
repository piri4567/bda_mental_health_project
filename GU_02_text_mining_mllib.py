# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Machine Learning with Spark MLlib — detecting emotional distress in posts
# MAGIC **Goal.** Build a prototype that reads a post and says *which emotion it expresses*, with a special focus on the three **distress** classes
# MAGIC (Depression, Anxiety, Sadness) that a wellbeing team would want to surface quickly.
# MAGIC
# MAGIC **Why MLlib.** Text models are expensive: every post must be tokenised, counted and weighted before any learning happens.
# MAGIC In MLlib this is a single **Pipeline** whose stages run distributed across the cluster, so the same code that trains on 40k posts trains on 40M.
# MAGIC The fitted pipeline is saved as one object and re-used for live data in notebook 04.
# MAGIC
# MAGIC | Stage | Purpose |
# MAGIC |---|---|
# MAGIC | `RegexTokenizer` + `StopWordsRemover` | split text into meaningful words |
# MAGIC | `CountVectorizer` → `IDF` | turn words into numbers, down-weighting very common words (TF-IDF) |
# MAGIC | `LogisticRegression` (multinomial) | learn which words point to which emotion |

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

from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer, IDF, VectorAssembler
from pyspark.ml.classification import LogisticRegression, NaiveBayes, DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
import pandas as pd, numpy as np

mh = spark.read.parquet(f"{OUT}/mental_health_clean")
LABELS = ["Anger", "Anxiety", "Depression", "Neutral", "Positive", "Sadness"]      # fixed order -> reproducible label index
DISTRESS = ["Anxiety", "Depression", "Sadness"]
label_map = F.create_map(*[x for i, l in enumerate(LABELS) for x in (F.lit(l), F.lit(float(i)))])
to_name = lambda c: F.element_at(F.array(*[F.lit(l) for l in LABELS]), (F.col(c) + 1).cast("int"))

data = mh.withColumn("label", F.element_at(label_map, F.col("Emotion")))
train, test = data.randomSplit([0.8, 0.2], seed=42)
print("train:", train.count(), "| test:", test.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Feature engineering (fit once, reuse everywhere)
# MAGIC `CountVectorizer` learns the vocabulary **from the training set only** (keeping up to 20,000 words, but only those that appear in at least 5 posts — in practice about 8,000); the test set never influences it,
# MAGIC so the evaluation stays honest.

# COMMAND ----------

featurizer = Pipeline(stages=[
    RegexTokenizer(inputCol="text_clean", outputCol="tokens", pattern="\\s+", minTokenLength=2),
    StopWordsRemover(inputCol="tokens", outputCol="words"),
    CountVectorizer(inputCol="words", outputCol="tf", vocabSize=20000, minDF=5),
    IDF(inputCol="tf", outputCol="features")])
featurizer_model = featurizer.fit(train)
vocab = featurizer_model.stages[2].vocabulary
print("vocabulary size:", len(vocab), "| sample:", vocab[:12])

# Materialise the features once. Iterative learners re-read their input many times; reading
# Parquet is far cheaper than re-tokenising the text on every pass.
(featurizer_model.transform(train).select("label", "features").write.mode("overwrite").parquet(f"{OUT}/feat_train"))
(featurizer_model.transform(test).select("label", "features", "Emotion", "n_words", "distress_signal")
                 .write.mode("overwrite").parquet(f"{OUT}/feat_test"))
train_f = spark.read.parquet(f"{OUT}/feat_train"); test_f = spark.read.parquet(f"{OUT}/feat_test")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Models: baseline vs. tuned Logistic Regression
# MAGIC We compare against **Naive Bayes** (a fast, classic text baseline) and tune the strength of regularisation of Logistic Regression with Spark's built-in
# MAGIC `TrainValidationSplit` (each candidate trained in Spark, scored on a held-out slice of the *training* data).

# COMMAND ----------

ev_f1  = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
ev_acc = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
scores = {}

nb_model = NaiveBayes(smoothing=1.0, modelType="multinomial").fit(train_f)
p = nb_model.transform(test_f); scores["Naive Bayes"] = (ev_acc.evaluate(p), ev_f1.evaluate(p))

lr = LogisticRegression(family="multinomial", maxIter=40, elasticNetParam=0.0)
grid = ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.1]).build()
tvs = TrainValidationSplit(estimator=lr, estimatorParamMaps=grid, evaluator=ev_f1, trainRatio=0.8, seed=42)
tvs_model = tvs.fit(train_f)
best_reg = grid[int(np.argmax(tvs_model.validationMetrics))][lr.regParam]
print("validation F1 per regParam:", dict(zip([0.001, 0.01, 0.1], np.round(tvs_model.validationMetrics, 4).tolist())), "-> best:", best_reg)
p = tvs_model.transform(test_f); scores["Logistic Regression (tuned)"] = (ev_acc.evaluate(p), ev_f1.evaluate(p))

pd.DataFrame(scores, index=["accuracy", "weighted F1"]).T.round(3)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Final model = one saved Pipeline
# MAGIC Now we fit **the complete pipeline** (text → features → classifier) on the training data with the chosen setting. This single object accepts *raw cleaned text* and returns an emotion,
# MAGIC which is exactly what a production system or the streaming job needs.

# COMMAND ----------

final_pipeline = Pipeline(stages=featurizer.getStages() + [LogisticRegression(family="multinomial", maxIter=40, regParam=best_reg)])
model = final_pipeline.fit(train)
model.write().overwrite().save(f"{OUT}/emotion_model")
test.select("ID", "Text", "Emotion").write.mode("overwrite").parquet(f"{OUT}/test_posts")   # held-out posts: replayed as a live feed in notebook 04

pred = (model.transform(test)
        .withColumn("pred_label", to_name("prediction"))
        .select("Emotion", "pred_label", "n_words", "distress_signal", "probability"))
pred_pdf = pred.select("Emotion", "pred_label", "n_words").toPandas()
acc = (pred_pdf.Emotion == pred_pdf.pred_label).mean()
print(f"test accuracy of the saved pipeline: {acc:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 · Where does the model succeed — and where does it get confused?

# COMMAND ----------

cm = pd.crosstab(pred_pdf.Emotion, pred_pdf.pred_label).reindex(index=LABELS, columns=LABELS, fill_value=0)
cm_pct = cm.div(cm.sum(axis=1), axis=0)

rows = []
for l in LABELS:
    tp = cm.loc[l, l]; prec = tp / max(cm[l].sum(), 1); rec = tp / cm.loc[l].sum()
    rows.append((l, cm.loc[l].sum(), prec, rec, 2 * prec * rec / (prec + rec)))
report = pd.DataFrame(rows, columns=["emotion", "test_posts", "precision", "recall", "f1"]).set_index("emotion").round(3)
display(report)

fig, ax = plt.subplots(figsize=(6.2, 5))
im = ax.imshow(cm_pct.values, cmap="Greens", vmin=0, vmax=1)
ax.set_xticks(range(6)); ax.set_xticklabels(LABELS, rotation=40, ha="right"); ax.set_yticks(range(6)); ax.set_yticklabels(LABELS)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cm_pct.values[i, j]:.0%}", ha="center", va="center", color="black" if cm_pct.values[i, j] > .45 else "white", fontsize=9)
ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title("Confusion matrix (share of each actual class)")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Reading the matrix:** each row is the *true* emotion; the diagonal is "got it right". Off-diagonal mass shows which emotions the model mixes up.
# MAGIC Emotions that people themselves find close (e.g. sadness vs. anxiety vs. anger) are naturally the hardest.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 · Business view: "is this post a distress signal?"
# MAGIC A wellbeing team does not need the exact label first; it needs to know **how many distressed posts we catch** (*recall*) and **how many alerts are false alarms** (*precision*).
# MAGIC We collapse the predictions into one question: does the model say Depression / Anxiety / Sadness?

# COMMAND ----------

d = pred_pdf.assign(actual_flag=pred_pdf.Emotion.isin(DISTRESS), pred_flag=pred_pdf.pred_label.isin(DISTRESS))
tp = (d.actual_flag & d.pred_flag).sum(); fp = (~d.actual_flag & d.pred_flag).sum(); fn = (d.actual_flag & ~d.pred_flag).sum()
print(f"distress alerts -> recall (caught): {tp/(tp+fn):.1%} | precision (alerts that were right): {tp/(tp+fp):.1%}")
print(f"posts missed: {fn:,} of {tp+fn:,} | false alarms: {fp:,} of {tp+fp:,} alerts")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6 · Is the model just measuring post *length*?
# MAGIC Notebook 01 showed Depression posts are about 6× longer than the rest. Two checks:
# MAGIC 1. a "model" that only sees **length** (a decision tree on characters and words);
# MAGIC 2. the real model evaluated **only on short posts** (< 40 words), where length cannot help.

# COMMAND ----------

asm = VectorAssembler(inputCols=["n_chars", "n_words"], outputCol="len_features")
len_train = asm.transform(train); len_test = asm.transform(test)
len_model = DecisionTreeClassifier(featuresCol="len_features", labelCol="label", maxDepth=4).fit(len_train)
len_acc = ev_acc.evaluate(len_model.transform(len_test))

short = pred_pdf[pred_pdf.n_words < 40]
short_acc = (short.Emotion == short.pred_label).mean()
dep_recall_short = ((short.Emotion == "Depression") & (short.pred_label == "Depression")).sum() / max((short.Emotion == "Depression").sum(), 1)
print(f"length-only model accuracy        : {len_acc:.3f}   (majority-class guess would be ~0.23)")
print(f"full model, all posts             : {acc:.3f}")
print(f"full model, short posts only (n={len(short):,}): {short_acc:.3f}")
print(f"Depression recall on short posts  : {dep_recall_short:.3f}  ({(short.Emotion=='Depression').sum()} short depression posts)")

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 4 – the model is not just counting length, but Depression is the fragile class.**
# MAGIC > A length-only model reaches ~42% accuracy (it can essentially only isolate the long Depression posts), whereas the text model scores ~94%, and ~95% on short posts — so it genuinely reads words.
# MAGIC > **But** the Depression class is the weakest: its recall is lowest overall, and on *short* posts it drops to ~37%. The words that define it (see section 7) are informal slang rather than depressive vocabulary,
# MAGIC > i.e. the model partly recognises the *writing context* of the long forum-style posts. Treat the Depression numbers as optimistic and re-validate on the client's own data before deployment.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7 · What does the model look at? (explainability for the client)
# MAGIC For a logistic regression, the largest positive coefficients of a class are the words that push a post *towards* that emotion.

# COMMAND ----------

lr_stage = model.stages[-1]
coef = np.array(lr_stage.coefficientMatrix.toArray())              # shape: classes x vocabulary
vocab = model.stages[2].vocabulary
top = {LABELS[i]: ", ".join(vocab[j] for j in np.argsort(-coef[i])[:10]) for i in range(len(LABELS))}
pd.set_option("display.max_colwidth", 200)
pd.DataFrame.from_dict(top, orient="index", columns=["words that most strongly signal this emotion"])

# COMMAND ----------

# MAGIC %md
# MAGIC > **Caveat on the high accuracy.** For Anger, Anxiety, Sadness and Positive the most influential words are the emotion words themselves ("angry", "worry", "sad", "love").
# MAGIC > In this dataset many posts literally *name* their emotion, which makes the task easier than real-world moderation, where distress is often implicit. The ~94% should be read as an upper bound.
# MAGIC > For Depression and Neutral the top words are slang, hashtags and tweet artefacts — a sign those classes come from different sources of text.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8 · Unsupervised extension: what do people with *Depression* posts talk about? (LDA topic model)
# MAGIC Labels tell us *how someone feels*; topic modelling tells us *what they are talking about*. We fit **Latent Dirichlet Allocation** (distributed in MLlib) on the Depression posts only.

# COMMAND ----------

from pyspark.ml.clustering import LDA
# Re-use the first two stages of the saved pipeline (tokenizer, stop-words) on Depression posts, then build a dedicated vocabulary:
# maxDF=0.20 drops words that appear in more than 20% of posts ("life", "people", ...) so topics are not all about the same generic words.
dep_words = model.stages[1].transform(model.stages[0].transform(train.filter(F.col("Emotion") == "Depression")))
cv_lda = CountVectorizer(inputCol="words", outputCol="tf_lda", vocabSize=3000, minDF=15, maxDF=0.20).fit(dep_words)
lda_vocab = cv_lda.vocabulary
lda_model = LDA(k=6, maxIter=20, featuresCol="tf_lda", seed=7, optimizer="online").fit(cv_lda.transform(dep_words))
for t in lda_model.describeTopics(8).collect():
    print(f"topic {t['topic']}: " + ", ".join(lda_vocab[i] for i in t["termIndices"]))

# COMMAND ----------

# MAGIC %md
# MAGIC > **Insight 5.** Even on noisy text, LDA surfaces recognisable themes inside Depression posts — e.g. *work and "nothing left"* (job, anymore), *school, therapy and medication* (therapy, mg),
# MAGIC > *eating, tiredness and family* (food, tired, mother), *venting/anger* and *reaching out* ("need", "talk", "anyone"). Some topics are less distinct (typical for LDA on short, noisy text; a few posts are not even in English).
# MAGIC > For the client this suggests a second, complementary tool: route posts to the *right kind of support* based on theme, not only on emotion.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC * One distributed **Pipeline** (TF-IDF → Logistic Regression) classifies 6 emotions; it was tuned with Spark's `TrainValidationSplit` and saved for reuse.
# MAGIC * The distress-alert view translates model quality into the metrics a wellbeing team understands (**caught** vs. **false alarms**).
# MAGIC * We stress-tested for the length shortcut and exposed the model's most influential words.
# MAGIC * LDA adds a topic layer on top of the emotion labels.
# MAGIC * Next: **03** – who is central in the interaction network (GraphFrames); **04** – scoring posts live with Structured Streaming.