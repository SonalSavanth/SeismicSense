"""
classifier.py — Agent 3: Event Classifier & Evaluator
------------------------------------------------------
Trains a balanced Random Forest model on leakage-free seismic features,
evaluates performance using macro-F1 and a confusion matrix,
and outputs predictions to CSV.

Jargon glossary:
- Random Forest: An ensemble of decision trees voting together to reduce errors.
- class_weight='balanced': Automatically increases the penalty when the model misclassifies
  rare classes (like shallow moonquakes), preventing the model from just guessing the majority class.
- Macro-F1 score: The average of the F1 scores across each class equally, ensuring rare
  classes are weighted just as heavily as dominant classes in the final grade.
"""

import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
FEATURES_FILE = os.path.join(DATA_DIR, "events_features.csv")
UNCLASSIFIED_FEATURES_FILE = os.path.join(DATA_DIR, "events_unclassified_features.csv")
SPLITS_FILE = os.path.join(DATA_DIR, "splits.json")
RESULTS_CSV = os.path.join(OUTPUT_DIR, "classified_events.csv")
UNCLASSIFIED_RESULTS_CSV = os.path.join(OUTPUT_DIR, "unclassified_predictions.csv")
CONF_MATRIX_PNG = os.path.join(OUTPUT_DIR, "confusion_matrix.png")


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: str) -> None:
    """Plot and save a dark-themed confusion matrix matching our visual style."""
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    # Display matrix with a blue colormap
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Label ticks
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=30, ha="right", color="white", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, color="white", fontsize=9)

    ax.set_xlabel("Predicted Label", color="white", fontsize=11, labelpad=10)
    ax.set_ylabel("True Ground Truth", color="white", fontsize=11, labelpad=10)
    ax.set_title("Apollo Seismic Event Confusion Matrix", color="white", fontsize=12, pad=12)

    # Fill cell text with contrast color
    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val < threshold else "black"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontweight="bold")

    # Clean borders
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()


def run() -> tuple[pd.DataFrame, float]:
    """Train Random Forest, evaluate on held-out test split, and save results."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n[Classifier] Loading features and split definitions...")
    df = pd.read_csv(FEATURES_FILE)
    with open(SPLITS_FILE, "r") as f:
        splits = json.load(f)

    train_idx = splits["train_indices"]
    test_idx = splits["test_indices"]
    feat_cols = splits["feature_cols"]
    classes = splits["target_classes"]

    X_train = df.loc[train_idx, feat_cols]
    y_train = df.loc[train_idx, "event_type"]
    X_test = df.loc[test_idx, feat_cols]
    y_test = df.loc[test_idx, "event_type"]

    print(f"  Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
    print(f"  Features used: {feat_cols}")

    # Train Random Forest with balanced class weights to compensate for severe imbalance
    print("\n[Classifier] Training Random Forest (balanced weights, 200 estimators)...")
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    # Feature Importance inspection
    print("\n  Feature Importances:")
    importances = sorted(zip(feat_cols, clf.feature_importances_), key=lambda x: x[1], reverse=True)
    for name, imp in importances:
        print(f"    {name:<15}: {imp * 100:>5.1f}%")

    # Predict on held-out test set
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)

    # Compute macro-F1 (unweighted average across all classes)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\n[Classifier] Model Evaluation on Test Set:")
    print(f"  >>> Macro-F1 Score: {macro_f1:.4f} <<<")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, labels=classes, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    plot_confusion_matrix(cm, classes, CONF_MATRIX_PNG)
    print(f"  ✓ Saved confusion matrix plot → {CONF_MATRIX_PNG}")

    # Generate predictions for the ENTIRE dataset (Deliverable 1)
    print("\n[Classifier] Generating predictions and confidence scores for all events...")
    full_preds = clf.predict(df[feat_cols])
    full_probs = clf.predict_proba(df[feat_cols]).max(axis=1)

    df["predicted_type"] = full_preds
    df["confidence"] = np.round(full_probs, 4)
    df["is_test_set"] = False
    df.loc[test_idx, "is_test_set"] = True

    df.to_csv(RESULTS_CSV, index=False)
    print(f"  ✓ Saved full classification results (Deliverable 1) → {RESULTS_CSV}")

    model_path = os.path.join(OUTPUT_DIR, "model.joblib")
    joblib.dump(clf, model_path)
    print(f"  ✓ Saved trained Random Forest model → {model_path}")

    # Classify the previously 'unclassified' Apollo events using the trained model
    if os.path.exists(UNCLASSIFIED_FEATURES_FILE):
        unclass_df = pd.read_csv(UNCLASSIFIED_FEATURES_FILE)
        unclass_preds = clf.predict(unclass_df[feat_cols])
        unclass_probs = clf.predict_proba(unclass_df[feat_cols]).max(axis=1)
        unclass_df["predicted_type"] = unclass_preds
        unclass_df["confidence"] = np.round(unclass_probs, 4)
        unclass_df.to_csv(UNCLASSIFIED_RESULTS_CSV, index=False)
        print(f"\n[Classifier] Classified {len(unclass_df)} previously 'unclassified' events → {UNCLASSIFIED_RESULTS_CSV}")
        for cls_name, cnt in unclass_df["predicted_type"].value_counts().items():
            print(f"    {cls_name:<15}: {cnt:>5}")

    return df, macro_f1


if __name__ == "__main__":
    run()
