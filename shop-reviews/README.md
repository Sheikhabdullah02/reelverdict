# Shop reviews

Do the words in a shop review agree with its stars? This checks 350,576 real Amazon reviews of gift cards, magazines and music, processed with Apache Spark.

![Share of reviews with mostly positive words, by stars](results/positive-words.png)

- **Unhappy reviews often sound happy.** 41% of one-star reviews use mostly positive words, such as "Love the magazine, but still have not received any!".
- **Words and stars agree only partly.** The correlation is 0.51: strongest for magazines (0.60), weaker for gift cards and music (0.47).
- **High accuracy can mislead.** The word score tells praise from complaint 88.2% of the time. Guessing "praise" every time gets 89.1%, because most reviews are positive.

[Reelverdict](../README.md) avoids this trap: it is tested on equal numbers of good and bad reviews.

## Run it

Needs Python and Java 17 or newer.

```bash
pip install -r requirements.txt
for f in Gift_Cards Digital_Music Magazine_Subscriptions; do
  curl -LO https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/$f.jsonl
done
python shop_reviews.py .
```

The download is about 160 MB. The analysis takes under a minute on four processor cores and writes three tables to `results/`.

## How it works

1. Spark reads the three files, then drops repeated and empty reviews.
2. [VADER](https://github.com/cjhutto/vaderSentiment), a word-based scorer, rates each review from -1 to +1. It never sees the stars.
3. A score of 0.05 or more counts as positive words, and -0.05 or less as negative.

## Limits

- VADER works from a word list, so it misses sarcasm and context.
- Three product groups are not all of Amazon.
- The 2023 count covers part of the year.

Data: Hou et al., *Bridging Language and Items for Retrieval and Recommendation* (2024), Amazon Reviews 2023.
