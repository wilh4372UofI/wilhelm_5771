"""
DGA domain classification baseline: leakage-controlled XGBoost.

Input CSV expected columns:
    dga       -> "dga" (malicious) or "legit" (benign)
    gozi      -> secondary identifier; intentionally NOT used as a feature
    <domain>  -> raw domain-name column (the third column)

Install:
    pip install pandas numpy scipy scikit-learn xgboost joblib

Run:
    python dga_xgboost_baseline.py --csv dga_domains_full.csv

The script:
  1. Deduplicates exact domains before splitting.
  2. Uses a stratified 80/20 train/test split.
  3. Runs 5-fold CV on the training partition.
  4. Fits all n-gram vocabularies and class centroids inside each fold.
  5. Fits the final model on all training data and evaluates once on the
     untouched test set.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


class DomainLexicalFeatures(BaseEstimator, TransformerMixin):
    """
    Fold-fitted character n-grams plus class-profile similarity/divergence.

    The vocabulary and benign/malicious n-gram profiles are learned only
    from the data passed to fit(). In cross-validation, that means only the
    current training fold contributes to these learned values.
    """

    def __init__(self, max_features=12000, top_k=500, smoothing=1e-6):
        self.max_features = max_features
        self.top_k = top_k
        self.smoothing = smoothing

    def fit(self, X, y):
        self.vectorizer_ = CountVectorizer(
            analyzer="char",
            ngram_range=(2, 3),
            max_features=self.max_features,
            lowercase=False,
            dtype=np.float32,
        )
        gram_matrix = self.vectorizer_.fit_transform(X).tocsr()
        y = np.asarray(y)

        self.profiles_ = {}
        for class_id in (0, 1):
            class_counts = np.asarray(
                gram_matrix[y == class_id].sum(axis=0)
            ).ravel().astype(np.float64)

            probabilities = (
                class_counts + self.smoothing
            ) / (
                class_counts.sum()
                + self.smoothing * len(class_counts)
            )

            top_indices = np.argsort(class_counts)[
                -min(self.top_k, len(class_counts)):
            ]

            self.profiles_[class_id] = (
                np.log(probabilities),
                top_indices,
            )

        return self

    @staticmethod
    def _basic_lexical_features(domains):
        # These are per-domain measurements; no corpus-wide statistics
        # are learned from validation or test data.
        s = pd.Series(domains, dtype="string")
        lengths = (
            s.str.len().fillna(1).clip(lower=1).to_numpy(dtype=np.float32)
        )
        digits = s.str.count(r"\d").to_numpy(dtype=np.float32)
        vowels = s.str.count(r"[aeiou]").to_numpy(dtype=np.float32)
        hyphens = s.str.count(r"[-_]").to_numpy(dtype=np.float32)
        dots = s.str.count(r"\.").to_numpy(dtype=np.float32)
        alphabetic = s.str.count(r"[a-z]").to_numpy(dtype=np.float32)

        return np.column_stack(
            [
                lengths,
                digits / lengths,
                vowels / lengths,
                hyphens,
                dots,
                alphabetic / lengths,
            ]
        ).astype(np.float32)

    def transform(self, X):
        gram_matrix = self.vectorizer_.transform(X).tocsr()

        row_sums = np.asarray(gram_matrix.sum(axis=1)).ravel().astype(
            np.float64
        )
        inverse_sums = np.divide(
            1.0,
            row_sums,
            out=np.zeros_like(row_sums),
            where=row_sums > 0,
        )
        normalized = gram_matrix.multiply(inverse_sums[:, None]).tocsr()

        # Sum(p * log(p)) for each domain; sparse zeros are omitted.
        entropy_term = np.zeros(gram_matrix.shape[0], dtype=np.float64)
        for row in range(gram_matrix.shape[0]):
            start, end = normalized.indptr[row], normalized.indptr[row + 1]
            values = normalized.data[start:end]
            if len(values):
                entropy_term[row] = np.sum(
                    values * np.log(values + self.smoothing)
                )

        extra = np.zeros((gram_matrix.shape[0], 4), dtype=np.float32)
        row_nnz = np.diff(gram_matrix.indptr)

        # Columns: Jaccard-to-benign, Jaccard-to-malicious,
        # KL-to-benign, KL-to-malicious.
        for column, class_id in enumerate((0, 1)):
            log_profile, top_indices = self.profiles_[class_id]

            intersection = np.asarray(
                gram_matrix[:, top_indices].getnnz(axis=1)
            ).ravel()

            union = row_nnz + len(top_indices) - intersection
            extra[:, column] = intersection / np.maximum(union, 1)

            cross_entropy_term = np.asarray(
                normalized @ log_profile
            ).ravel()
            extra[:, 2 + column] = entropy_term - cross_entropy_term

        lexical = self._basic_lexical_features(X)

        return hstack(
            [
                gram_matrix,
                csr_matrix(extra),
                csr_matrix(lexical),
            ],
            format="csr",
        )


def make_pipeline(args):
    return Pipeline(
        [
            (
                "features",
                DomainLexicalFeatures(
                    max_features=args.max_features,
                    top_k=args.top_k,
                ),
            ),
            (
                "xgb",
                XGBClassifier(
                    n_estimators=args.n_estimators,
                    max_depth=args.max_depth,
                    learning_rate=args.learning_rate,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    # Report's proposed malicious-class weight:
                    scale_pos_weight=2.0,
                    tree_method="hist",
                    n_jobs=args.n_jobs,
                    random_state=42,
                ),
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="dga_domains_full.csv")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-features", type=int, default=12000)
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument("--n-estimators", type=int, default=80)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.10)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--output-dir", default="dga_model_output")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    if df.shape[1] < 3:
        raise ValueError("Expected at least three columns in the input CSV.")

    label_col = df.columns[0]
    domain_col = df.columns[2]

    # Keep only the label and domain. The second column is an identifier
    # (malware family / benign source), not a model feature.
    data = df[[label_col, domain_col]].copy()
    data.columns = ["label", "domain"]
    data["domain"] = data["domain"].astype(str).str.lower().str.strip()
    data["label"] = data["label"].astype(str).str.lower().str.strip()
    data = data[data["label"].isin(["dga", "legit"])].dropna()

    # Remove repeated domains before splitting so the same domain cannot
    # appear in both train and test partitions.
    before = len(data)
    data = data.drop_duplicates(subset=["domain"], keep="first")
    duplicates_removed = before - len(data)

    X = data["domain"].to_numpy()
    y = (data["label"] == "dga").astype(np.int8).to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Both 'dga' and 'legit' labels must be present.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    print(f"Rows after deduplication: {len(data):,}")
    print(f"Duplicate domains removed: {duplicates_removed:,}")
    print(f"Train rows: {len(X_train):,}; test rows: {len(X_test):,}")
    print(
        "Train class counts [benign, malicious]:",
        np.bincount(y_train).tolist(),
    )
    print(
        "Test class counts [benign, malicious]:",
        np.bincount(y_test).tolist(),
    )

    # Five-fold CV happens ONLY inside the training partition. Each fold
    # gets its own vectorizer and its own class n-gram centroids.
    cv = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=42,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    model = make_pipeline(args)
    print("\nStarting training-partition cross-validation...")
    start = time.time()
    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        verbose=1,
    )

    cv_summary = {}
    print("\n5-fold cross-validation results (training partition):")
    for metric in scoring:
        values = cv_results[f"test_{metric}"]
        cv_summary[metric] = {
            "fold_scores": [float(v) for v in values],
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
        print(
            f"{metric:18s}: {np.mean(values):.4f} "
            f"+/- {np.std(values):.4f}"
        )
    print(f"CV elapsed seconds: {time.time() - start:.1f}")

    # Fit once on the complete training partition; evaluate once on test.
    print("\nFitting final model on the full training partition...")
    final_model = make_pipeline(args)
    final_model.fit(X_train, y_train)

    probabilities = final_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(np.int8)

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_malicious": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall_malicious": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_malicious": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "confusion_matrix_labels_order": [
            "benign (0)",
            "malicious (1)",
        ],
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["benign", "malicious"],
            output_dict=True,
            zero_division=0,
        ),
        "decision_threshold": 0.50,
    }

    print("\nUntouched test-set results (threshold = 0.50):")
    print(f"Accuracy:           {test_metrics['accuracy']:.4f}")
    print(f"Malicious precision:{test_metrics['precision_malicious']:.4f}")
    print(f"Malicious recall:   {test_metrics['recall_malicious']:.4f}")
    print(f"Malicious F1:       {test_metrics['f1_malicious']:.4f}")
    print(f"ROC AUC:            {test_metrics['roc_auc']:.4f}")
    print(f"Average precision:  {test_metrics['average_precision']:.4f}")
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
    print(np.asarray(test_metrics["confusion_matrix"]))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["benign", "malicious"],
            zero_division=0,
        )
    )

    # Save model and experiment metrics.
    joblib.dump(final_model, output_dir / "dga_xgboost_pipeline.joblib")
    results = {
        "dataset_rows_after_deduplication": int(len(data)),
        "duplicates_removed": int(duplicates_removed),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class": "dga / malicious",
        "cv": cv_summary,
        "test": test_metrics,
        "parameters": vars(args),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved model and metrics to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
