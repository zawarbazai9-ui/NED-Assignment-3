"""
DeliveryIQ Starter (Class 5 TA Sprint) - File 2 of 4: train.py
==============================================================
Run from repo root:
  python week3/day2/08_deliveryiq_starter/train.py

Splits data cleanly (60/20/20 stratified), compares baseline vs candidate models on
validation rows, and saves the winning Pipeline to `artifacts/deliveryiq_v1.joblib`.
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import (
    DEFAULT_CUTOFF,
    SAFE_FEATURES,
    TARGET_COL,
    add_domain_features,
    build_pipeline,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"


def train_and_save() -> pd.DataFrame:
    """Compare baseline + candidate pipelines on validation and save the best model."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]

    # Stratified 60 / 20 / 20 split (test stays sealed until all decisions are locked).
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )

    candidates = [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
        ("DecisionTree(depth=3)", DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("DecisionTree(depth=5)", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ("RandomForest(depth=6)", RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=42
        )),
        ("RandomForest(depth=None)", RandomForestClassifier(
            n_estimators=100, random_state=42
        )),
    ]

    rows = []
    best_name = ""
    best_f1 = -1.0
    best_pipe = None

    for name, clf in candidates:
        pipe = build_pipeline(clf).fit(X_train, y_train)
        positive_class_index = list(pipe.classes_).index(1)
        val_probs = pipe.predict_proba(X_val)[:, positive_class_index]
        val_preds = (val_probs >= DEFAULT_CUTOFF).astype(int)
        val_f1 = f1_score(y_val, val_preds, zero_division=0)
        rows.append({
            "Model": name,
            "Cutoff": DEFAULT_CUTOFF,
            "Val Precision": round(precision_score(y_val, val_preds, zero_division=0), 2),
            "Val Recall": round(recall_score(y_val, val_preds, zero_division=0), 2),
            "Val F1": round(val_f1, 2),
        })
        if name != "DummyClassifier" and val_f1 > best_f1:
            best_f1 = val_f1
            best_name = name
            best_pipe = pipe

    assert best_pipe is not None

    # Refit the selected model only after validation decisions are locked.
    X_train_final = pd.concat([X_train, X_val])
    y_train_final = pd.concat([y_train, y_val])
    winner_model = dict(
        (name, clf) for name, clf in candidates
    )[best_name]
    best_pipe = build_pipeline(winner_model).fit(X_train_final, y_train_final)
    positive_class_index = list(best_pipe.classes_).index(1)
    test_probs = best_pipe.predict_proba(X_test)[:, positive_class_index]
    test_preds = (test_probs >= DEFAULT_CUTOFF).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

    print("\n=== Sealed Test Set (read only after model selection) ===")
    print(f"Metrics at chosen cutoff: {DEFAULT_CUTOFF:.2f}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(
        "Test precision={:.3f}, recall={:.3f}, F1={:.3f}".format(
            precision_score(y_test, test_preds, zero_division=0),
            recall_score(y_test, test_preds, zero_division=0),
            f1_score(y_test, test_preds, zero_division=0),
        )
    )

    test_rows = X_test.copy()
    test_rows["actual_late"] = y_test
    test_rows["predicted_late"] = test_preds
    test_rows["predicted_late_probability"] = test_probs
    fp_rows = test_rows[
        (test_rows["actual_late"] == 0) & (test_rows["predicted_late"] == 1)
    ]
    fn_rows = test_rows[
        (test_rows["actual_late"] == 1) & (test_rows["predicted_late"] == 0)
    ]
    if not fp_rows.empty:
        print("\nExample false alarm:")
        print(fp_rows.iloc[0].to_string())
    if not fn_rows.empty:
        print("\nExample missed late order:")
        print(fn_rows.iloc[0].to_string())

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)

    scoreboard = pd.DataFrame(rows)
    print("=== DeliveryIQ Validation Scoreboard ===")
    print(scoreboard.to_string(index=False))
    print(
        f"\nSaved winner ({best_name}, validation F1={best_f1:.2f} "
        f"at cutoff={DEFAULT_CUTOFF:.2f}) -> {ARTIFACT_PATH}"
    )
    return scoreboard


if __name__ == "__main__":
    train_and_save()
