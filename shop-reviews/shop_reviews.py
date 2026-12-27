"""Do the words in a shop review agree with its stars? Real Amazon reviews, processed with Spark.

Usage: python shop_reviews.py DATA_FOLDER   (see README for the three files)
"""
import sys
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FILES = {"Gift cards": "Gift_Cards", "Music": "Digital_Music", "Magazines": "Magazine_Subscriptions"}
OUT = Path(__file__).parent / "results"


@F.pandas_udf(DoubleType())
def tone(text: pd.Series) -> pd.Series:
    """-1 is very negative, +1 very positive. It reads only the words, never the stars."""
    scorer = SentimentIntensityAnalyzer()
    return text.map(lambda t: scorer.polarity_scores(t)["compound"])


def load(spark, folder):
    parts = []
    for name, file in FILES.items():
        d = spark.read.schema("rating double, title string, text string, asin string, user_id string, timestamp long").json(f"{folder}/{file}.jsonl")
        parts.append(d.withColumn("category", F.lit(name)))
    d = parts[0].unionByName(parts[1]).unionByName(parts[2])
    d = d.dropDuplicates(["user_id", "asin", "timestamp", "text"]).withColumn("words", F.concat_ws(". ", "title", "text"))
    d = d.filter(F.length(F.trim("text")) > 0).filter(F.col("rating").between(1, 5))
    return d.withColumn("tone", tone("words")).withColumn("year", F.year(F.to_timestamp(F.col("timestamp") / 1000)))


def main(folder):
    spark = SparkSession.builder.master("local[*]").config("spark.driver.memory", "4g").config("spark.sql.session.timeZone", "UTC").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    d = load(spark, folder).cache()
    OUT.mkdir(exist_ok=True)

    praise, complaint = F.col("tone") >= 0.05, F.col("tone") <= -0.05
    summary = [F.count("*").alias("reviews"), F.avg("tone").alias("average_tone"),
               F.avg(praise.cast("int")).alias("share_positive_words"), F.avg(complaint.cast("int")).alias("share_negative_words")]
    stars = d.groupBy("rating").agg(*summary).orderBy("rating").toPandas()
    category = d.groupBy("category").agg(*summary, F.avg("rating").alias("average_stars"), F.corr("rating", "tone").alias("correlation")).orderBy("category").toPandas()
    year = d.groupBy("year").agg(F.count("*").alias("reviews"), F.avg("rating").alias("average_stars")).orderBy("year").toPandas()
    for name, table in {"by-stars": stars, "by-category": category, "by-year": year}.items():
        table.round(4).to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")

    clear = d.filter("rating != 3")
    right = clear.agg(F.avg(((F.col("rating") > 3) == praise).cast("int"))).first()[0]
    print(f"\n{d.count():,} reviews, correlation {d.corr('rating', 'tone'):.3f}")
    print(f"praise or complaint judged correctly for {right:.1%} of {clear.count():,} reviews; always guessing praise gets {clear.agg(F.avg((F.col('rating') > 3).cast('int'))).first()[0]:.1%}")
    spark.stop()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
