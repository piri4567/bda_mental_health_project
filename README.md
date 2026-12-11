# Social-Media Wellbeing Monitor

A Big Data Analytics prototype developed using **Apache Spark / PySpark on Databricks**, designed to monitor emotional wellbeing on social media through text mining and network analysis.

The project was developed for an imaginary client, *BigDataCompany*, as part of the **Big Data Analysis 2026/2027** course at **NOVA IMS**.

### Group U

| Team Member | Student Number |
|---|---|
| Afonso Fonseca | 20241781 |
| David Morais | 20241759 |
| Jaime Abreu | 20241823 |
| Martinho Abreu | 20241687 |
| Pedro Jorge | 202418919 |

## The idea in one paragraph

A social platform wants to (1) spot posts that express **emotional distress** and (2) understand **who is influential** in its interaction network, so support resources reach people faster.
Both problems are big-data problems in different ways: text has to be cleaned and turned into numbers at scale, graphs need iterative algorithms that explode on a single machine,
and alerts are only useful if they arrive while the conversation is happening. This project shows how **one engine (Spark)** handles all three.

## What's inside

| Notebook | Spark component | What it does |
|---|---|---|
| [`GU_01_data_engineering_eda.ipynb`](GU_01_data_engineering_eda.ipynb) | DataFrames, SparkSQL, data pipelines | Explicit schemas, text cleaning, data-quality diagnosis, repair of corrupted account IDs, weighted edge/vertex tables, SQL exploration, Parquet hand-off |
| [`GU_02_text_mining_mllib.ipynb`](GU_02_text_mining_mllib.ipynb) | **MLlib** | TF-IDF + logistic regression pipeline for 6 emotions, tuning with `TrainValidationSplit`, Naive Bayes baseline, "is it just length?" robustness check, explainability, LDA topic model |
| [`GU_03_graph_graphframes.ipynb`](GU_03_graph_graphframes.ipynb) | **GraphFrames** | Degrees (including weighted in-degree), PageRank, connected components, motif finding (reciprocity), label propagation, outreach shortlist |
| [`GU_04_streaming_bonus.ipynb`](GU_04_streaming_bonus.ipynb) | **Structured Streaming** (bonus) | Replays held-out posts as a live feed; scores them with the saved MLlib model; stateful 10-minute window counts; throughput stats |
| [`GU_utils.py`](GU_utils.py) | shared code | Text-cleaning function reused for training (batch) and serving (streaming) |

## Headline findings

* **Distress detection works on this data:** 93.9% accuracy over 6 emotions; as a binary "distress alert" the model catches 93.5% of distress posts with 97.8% precision.
* **…but read it as an upper bound.** Many posts literally name their emotion ("sad", "angry"), and the Depression class comes from a different writing context (posts ~6× longer).
  On short posts (< 40 words), Depression recall drops to 36.3%. Validate on the client's own data before deployment.
* **Followers ≠ influence:** only 8 of the top 100 accounts by followers are also in the top 100 by PageRank.
* **The network is a hub-and-spoke broadcast structure:** 61.8% of accounts sit in one giant component; only 3.5% of directed edges are reciprocated and ~32% of raw interactions are accounts replying in their own threads; Label Propagation finds audience clusters of up to 2,130 accounts around hubs.
* **Same model, batch or live:** streamed predictions reach 93.8% accuracy (matching batch evaluation) at 149.6 posts/sec end-to-end; 99.1% of high-confidence alerts (735 of 742) were true distress posts.

## Data

Datasets come from the course (Topic 1, *Text Mining on Mental Health*) and are **not included** in this repository.

| File | Content |
|---|---|
| `mental_health.csv` | ~43k social-media posts labelled Positive / Neutral / Anger / Depression / Sadness / Anxiety |
| `twitter_graph.csv` | ~549k directed Twitter/X interactions with account attributes |

Data-quality notes handled in notebook 01: account IDs stored in scientific notation (precision lost upstream; repair verified with a profile-fingerprint check), self-interactions (~32% of rows), repeated interactions, missing profiles, and a `verified` flag that is never `True`.
The two datasets share no identifiers, so they are analysed side by side rather than joined.

## How to run (Databricks Free Edition)

1. In Catalog, create the Volume `/Volumes/workspace/default/bda_project/` and upload `mental_health.csv` and `twitter_graph.csv`.
2. Import the four notebooks **and `GU_utils.py` into the same workspace folder**.
3. Run the notebooks in order **01 → 02 → 03 → 04** (each reads what the previous one wrote to `…/outputs`).
4. If your Volume path differs, change `BASE` in each notebook's setup cell.

The notebooks auto-detect the environment, so they also run on a local PySpark install (put the CSVs in a local `data/` folder, or change the paths in the setup cell).
For notebook 03 locally you additionally need the GraphFrames JAR, e.g. `pyspark --packages graphframes:graphframes:<version matching your Spark>`.

## Honest limitations

* **GraphFrames engine:** notebook 03 tries native GraphFrames first and falls back to an equivalent DataFrame implementation (including iterative Label Propagation) when Spark Connect / Serverless blocks GraphFrames extensions, printing which engine produced each result.
  Triangle count exists only in GraphFrames and is skipped when unavailable. Label Propagation is synchronous, which on hub-and-spoke graphs can split a hub from its audience; notebook 03 checks and reports this.
* **Streaming is simulated:** held-out posts are replayed from files with synthetic timestamps; in production only the source (`readStream`) would change (Kafka, Event Hubs, …).
  It uses `trigger(availableNow=True)`, the portable mode on serverless compute.
* **Scale:** the sample fits on one laptop. Spark is justified by how the code scales (volume), how it mixes text, tables and graphs (variety),
  and by streaming (velocity) - not by this file's size.
* The text model's accuracy reflects keyword-labelled data (see notebook 02) and is not a clinical tool.

## Tech stack

Apache Spark / PySpark (DataFrames, SparkSQL, MLlib, Structured Streaming) · GraphFrames · Databricks · Python · matplotlib

## Repository layout

```
├── GU_01_data_engineering_eda.ipynb
├── GU_02_text_mining_mllib.ipynb
├── GU_03_graph_graphframes.ipynb
├── GU_04_streaming_bonus.ipynb
├── GU_utils.py
├── GU_presentation.pdf
└── README.md
```
