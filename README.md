# Reelverdict: sentiment analysis of IMDB reviews

Is a film review positive or negative? Three models learned from 25,000 IMDB reviews and were tested on 25,000 others. The simplest one won.

![Accuracy of the three models](results/accuracy.png)

| Model | Accuracy | F1 | Training time |
|---|---|---|---|
| **Word weights (TF-IDF) with logistic regression** | **89.4%** | 0.894 | 19 s |
| Convolutional neural network (CNN) | 87.7% | 0.877 | 56 s |
| Recurrent neural network (LSTM) | 84.7% | 0.852 | 111 s |

Certain words give a review away, so counting them works well. The neural networks also saw only the first 256 words of each review, while the simple model saw all of it. That gives the simple model an advantage, as many reviews save the verdict for the end.

## Also here

[**Shop reviews**](shop-reviews/): do words and stars agree in 350,576 real Amazon reviews? 41% of one-star reviews still use mostly positive words.

## Run it

```bash
pip install -r requirements.txt
python reelverdict.py
```

This downloads the reviews, trains all three models and rewrites `results/`. It takes about five minutes on an ordinary processor. Exact scores may shift slightly between runs.

## Limits

- Each model was trained once, with settings chosen by hand. Larger or tuned networks could do better.
- The reviews are in English and clearly positive or negative. Mixed opinions were left out of the dataset.
