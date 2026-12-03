# How to run the project on Databricks Free Edition

1. **Upload data.** Catalog → `workspace` → `default` → create a Volume named `bda_project`. Upload `mental_health.csv` and `twitter_graph.csv`
   (from the *Text Mining on Mental Health* folder of the zip) plus `GU_utils.py`. The notebooks expect `/Volumes/workspace/default/bda_project/`
   (change `BASE` in the setup cell if you use another path).
2. **Import the 4 notebooks** (Workspace → Import) into the same folder as `GU_utils.py` (copy it there too, so `from GU_utils import ...` works).
3. **Run in order:** 01 → 02 → 03 → 04. Each notebook reads what the previous one wrote to `/Volumes/.../outputs`.
4. **Re-run on Databricks before submitting**: the handout grades only executed notebooks, and outputs here were produced on a local Spark 4.3 session.
5. Notebook 03 prints which engine produced each result ("GraphFrames" or "DataFrame fallback"). If you see fallback on Databricks, GraphFrames' algorithms
   are not available on your compute (known limitation on serverless) - mention it in the discussion.
6. Zip as `GU_project.zip` containing the 4 notebooks, `GU_utils.py` and `GU_presentation.pdf` (nothing else; keep the README out of the zip).
