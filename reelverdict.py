"""Is a film review positive or negative? Compare TF-IDF + logistic regression, a CNN and an LSTM on 50,000 IMDB reviews."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers

SEED, VOCABULARY, LENGTH = 42, 10_000, 256
OUT = Path("results")


def score(truth, predicted, seconds):
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, average="binary")
    return {"accuracy": (truth == predicted).mean(), "precision": precision, "recall": recall, "f1": f1,
            "training_seconds": round(seconds), "confusion_matrix": confusion_matrix(truth, predicted).tolist()}


def baseline(train, y_train, test):
    words = {index + 3: word for word, index in tf.keras.datasets.imdb.get_word_index().items()}
    # 0 to 3 are padding, start, unknown and unused markers, not words
    text = lambda reviews: [" ".join(words.get(i, "") for i in review if i > 3) for review in reviews]
    vectors = TfidfVectorizer(max_features=VOCABULARY, ngram_range=(1, 2))
    model = LogisticRegression(max_iter=1000).fit(vectors.fit_transform(text(train)), y_train)
    return model.predict(vectors.transform(text(test)))


def network(reader, X_train, y_train, X_test):
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train)
    model = tf.keras.Sequential([layers.Embedding(VOCABULARY, 128), *reader, layers.Dense(64, activation="relu"),
                                 layers.Dropout(0.5), layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model.fit(X_fit, y_fit, validation_data=(X_val, y_val), epochs=10, batch_size=64, callbacks=[stop], verbose=2)
    return (model.predict(X_test, batch_size=256, verbose=0).ravel() >= 0.5).astype(int)


def main():
    tf.keras.utils.set_random_seed(SEED)
    (train, y_train), (test, y_test) = tf.keras.datasets.imdb.load_data(num_words=VOCABULARY)
    pad = lambda reviews: tf.keras.utils.pad_sequences(reviews, maxlen=LENGTH, padding="post", truncating="post")
    X_train, X_test = pad(train), pad(test)
    cnn = [layers.Conv1D(128, 5, activation="relu"), layers.GlobalMaxPooling1D()]
    models = {
        "TF-IDF + logistic regression": lambda: baseline(train, y_train, test),
        "CNN": lambda: network(cnn, X_train, y_train, X_test),
        "LSTM": lambda: network([layers.Bidirectional(layers.LSTM(64))], X_train, y_train, X_test),
    }
    OUT.mkdir(exist_ok=True)
    results = {}
    for name, run in models.items():
        start = time.time()
        results[name] = score(y_test, run(), time.time() - start)
        print(name, results[name], flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=2))

    table = pd.DataFrame(results).T.drop(columns="confusion_matrix")
    table.astype(float).round(4).to_csv(OUT / "results.csv", index_label="model")
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    bars = ax.barh(table.index[::-1], table["accuracy"][::-1].astype(float) * 100, color="#0b7d8c", height=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=6, fontsize=12)
    ax.set(xlim=(0, 100), xlabel="Reviews classified correctly (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "accuracy.png", dpi=160)


if __name__ == "__main__":
    main()
