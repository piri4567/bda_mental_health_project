"""Shared helpers for the BigDataCompany prototype (used by notebooks 01, 02 and 04).

Keeping the text-cleaning logic in ONE place guarantees that batch training data (notebook 01)
and live streaming data (notebook 04) are prepared in exactly the same way.
"""
import pyspark.sql.functions as F

LABELS = ["Anger", "Anxiety", "Depression", "Neutral", "Positive", "Sadness"]   # fixed order = label index used by the model
DISTRESS = ["Anxiety", "Depression", "Sadness"]


def clean_posts(df, text_col="Text"):
    """Standardise raw post text. Pure column expressions -> works for batch AND streaming DataFrames."""
    t = F.lower(F.col(text_col))
    t = F.regexp_replace(t, r"&[a-z0-9#]+;", " ")               # HTML entities (e.g. &amp;, &#x200b;)
    t = F.regexp_replace(t, r"\bhttps?\S*|\bwww\.\S+", " ")     # URLs (including malformed httpst... links)
    t = F.regexp_replace(t, r"\bampx200b|\bamp\b", " ")         # leftovers of "&amp;" / "&amp;#x200B;" whose "&" was stripped upstream
    t = F.regexp_replace(t, r"[^a-z' ]", " ")                   # keep letters/apostrophes
    t = F.regexp_replace(t, r"\s+", " ")                        # collapse whitespace
    return (df.withColumn("text_clean", F.trim(t))
              .withColumn("n_chars", F.length("text_clean"))
              .withColumn("n_words", F.when(F.col("text_clean") == "", 0)          # split("") would return [""] -> 1 word
                                        .otherwise(F.size(F.split("text_clean", " ")))))
