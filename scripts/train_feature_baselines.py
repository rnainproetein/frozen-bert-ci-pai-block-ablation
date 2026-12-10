import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from train import atomic_write_json, expected_calibration_error, save_predictions


def load_split(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def classification_metrics(labels, predictions, confidences=None):
    result = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "unique_predictions": int(len(set(predictions))),
        "samples": int(len(labels)),
    }
    result["ece"] = (
        expected_calibration_error(labels, predictions, confidences)
        if confidences is not None
        else None
    )
    return result


def prediction_records(rows, predictions, confidences=None):
    records = []
    for index, (row, prediction) in enumerate(zip(rows, predictions)):
        record = {
            "id": int(row.get("id", index)),
            "label": int(row["label"]),
            "prediction": int(prediction),
        }
        if confidences is not None:
            record["confidence"] = float(confidences[index])
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--output_dir", default="results/baselines")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    splits = {
        name: load_split(data_dir / f"{name}.jsonl")
        for name in ("train", "val", "test")
    }
    y_train = [row["label"] for row in splits["train"]]
    y_val = [row["label"] for row in splits["val"]]
    y_test = [row["label"] for row in splits["test"]]
    started = time.perf_counter()

    majority = Counter(y_train).most_common(1)[0][0]
    results = {
        "status": "complete",
        "majority": {
            "majority_label": int(majority),
            "val": classification_metrics(y_val, [majority] * len(y_val)),
            "test": classification_metrics(y_test, [majority] * len(y_test)),
        },
        "logistic_regression": {},
        "config": {
            "seed": args.seed,
            "vectorizer": "TF-IDF word 1-3 grams on whitespace tokens, fit on train only",
            "classifier": "LogisticRegression(C=1.0, max_iter=500, solver=lbfgs)",
        },
    }

    for feature in ("S", "P", "R"):
        print(f"Training {feature} logistic-regression baseline")
        vectorizer = TfidfVectorizer(
            tokenizer=str.split,
            preprocessor=None,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 3),
            min_df=2,
        )
        x_train = vectorizer.fit_transform(row[feature] for row in splits["train"])
        x_val = vectorizer.transform(row[feature] for row in splits["val"])
        x_test = vectorizer.transform(row[feature] for row in splits["test"])
        classifier = LogisticRegression(
            C=1.0,
            max_iter=500,
            solver="lbfgs",
            random_state=args.seed,
        )
        classifier.fit(x_train, y_train)

        feature_result = {"vocabulary_size": int(len(vectorizer.vocabulary_))}
        for split_name, x_split, labels in (
            ("val", x_val, y_val),
            ("test", x_test, y_test),
        ):
            probabilities = classifier.predict_proba(x_split)
            predictions = classifier.classes_[probabilities.argmax(axis=1)]
            confidences = probabilities.max(axis=1)
            feature_result[split_name] = classification_metrics(
                labels, predictions, confidences
            )
            records = prediction_records(splits[split_name], predictions, confidences)
            save_predictions(
                output_dir / "predictions" / f"{feature}_logreg_{split_name}.jsonl",
                records,
            )
        results["logistic_regression"][feature] = feature_result
        print(
            f"{feature}: Val Macro-F1={feature_result['val']['macro_f1']:.4f}, "
            f"Test Macro-F1={feature_result['test']['macro_f1']:.4f}"
        )

    results["runtime_seconds"] = float(time.perf_counter() - started)
    output_file = output_dir / "form_feature_baselines.json"
    atomic_write_json(output_file, results)
    print(f"Saved baselines to {output_file}")


if __name__ == "__main__":
    main()
