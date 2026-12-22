"""
Machine Learning Pipeline & SHAP Explainability Engine.

Trains a Scikit-learn Pipeline (ColumnTransformer + RandomForestClassifier)
to predict `recommendation_class` and generates SHAP waterfall plots for
local interpretability and feature attribution.
"""

import os
from typing import Dict, Any, Tuple, Optional, List
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Feature Definitions
NUMERIC_FEATURES = [
    "monthly_income",
    "fixed_expenses",
    "current_emis",
    "item_price",
    "monthly_maintenance",
    "resale_value_pct",
    "importance_score",
    "uses_per_month",
    "lifespan_months",
]

CATEGORICAL_FEATURES = ["category"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "recommendation_class"

CLASS_LABELS: Dict[int, str] = {
    0: "Reject (High Debt Risk / Negative Utility)",
    1: "Buy Outright (Comfortably Affordable)",
    2: "Save Up / Cooling-Off (72h Behavioral Lock)",
    3: "Finance via Safe EMI (Within 20% DTI Cap)",
}


def build_pipeline() -> Pipeline:
    """
    Constructs a Scikit-learn Pipeline with ColumnTransformer and RandomForestClassifier.
    Uses modern Scikit-learn practices (no deprecated methods).
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    rf_classifier = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", rf_classifier),
        ]
    )
    return pipeline


def train_and_evaluate(
    data_path: str = "synthetic_purchases.csv",
    model_save_path: str = "models/recommender_rf.joblib",
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Trains the pipeline on synthetic data, logs evaluation metrics, and persists the model.
    """
    print(f"[*] Loading dataset from {data_path}...")
    if not os.path.exists(data_path):
        from data_generator import generate_synthetic_data
        df = generate_synthetic_data(num_samples=5000, output_path=data_path)
    else:
        df = pd.read_csv(data_path)

    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"[*] Training pipeline on {len(X_train)} samples...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("\n--- Pipeline Evaluation Metrics ---")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"Macro F1-Score: {macro_f1:.4f}\n")
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[f"Class {k}: {CLASS_LABELS[k]}" for k in sorted(CLASS_LABELS.keys())],
        )
    )

    # Prepare model artifact bundle
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    artifact_bundle = {
        "pipeline": pipeline,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ALL_FEATURES,
        "class_labels": CLASS_LABELS,
        "metrics": {
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
        },
    }

    joblib.dump(artifact_bundle, model_save_path)
    print(f"[+] Serialized model pipeline successfully to {model_save_path}")

    return pipeline, artifact_bundle


RAW_TO_CLEAN_FEATURE_MAP: Dict[str, str] = {
    "monthly_income": "Monthly Income",
    "fixed_expenses": "Fixed Expenses",
    "current_emis": "Current EMIs",
    "item_price": "Item Price",
    "monthly_maintenance": "Monthly Maintenance",
    "resale_value_pct": "Resale Value %",
    "importance_score": "Importance Score",
    "uses_per_month": "Uses Per Month",
    "lifespan_months": "Lifespan (Months)",
}


def clean_feature_label(raw_feature_name: str) -> str:
    """
    Translates raw and one-hot encoded feature names into clean, readable labels.
    E.g.: 'importance_score' -> 'Importance Score'
          'cat__category_Fashion' or 'category_Fashion' -> 'Category: Fashion'
    """
    cleaned = raw_feature_name.replace("num__", "").replace("cat__", "")
    if cleaned in RAW_TO_CLEAN_FEATURE_MAP:
        return RAW_TO_CLEAN_FEATURE_MAP[cleaned]
    if cleaned.startswith("category_"):
        cat_val = cleaned.replace("category_", "").strip()
        return f"Category: {cat_val}"
    return cleaned.replace("_", " ").title()


def generate_shap_explanation(
    artifact_bundle: Dict[str, Any],
    input_record: pd.DataFrame,
    target_class: Optional[int] = None,
    min_impact_threshold: float = 0.02,
) -> Tuple[plt.Figure, List[Dict[str, Any]]]:
    """
    Computes SHAP waterfall plot and feature attributions with UX enhancements:
    - Clean human-readable feature titles
    - Categorical translations (e.g. 'Category: Fashion')
    - Suppression of normalized/scaled values on the y-axis
    - X-axis translation: E[f(X)] -> 'Base Probability', f(x) -> 'Final Confidence'
    - Financial color psychology: #2ecc71 (green) for positive, #e74c3c (red) for negative
    - Pruning of negligible factors (< 2% impact) and hiding 'other features' row
    - Stripped redundant plot title
    """
    import matplotlib.colors as mcolors

    pipeline = artifact_bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Transform raw input row through preprocessor
    X_transformed = preprocessor.transform(input_record)

    # Retrieve transformed feature names and map to clean labels
    raw_feature_names = preprocessor.get_feature_names_out()
    clean_feature_names = [clean_feature_label(f) for f in raw_feature_names]

    # Predict class if not specified
    if target_class is None:
        predicted_class = int(pipeline.predict(input_record)[0])
    else:
        predicted_class = int(target_class)

    # Initialize SHAP TreeExplainer
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer(X_transformed)

    # Extract raw values and base value for predicted class
    if len(shap_values.shape) == 3:
        raw_vals = shap_values.values[0, :, predicted_class]
        base_val = shap_values.base_values[0, predicted_class]
    else:
        raw_vals = shap_values.values[0]
        base_val = shap_values.base_values[0]

    # Filter negligible factors (< 2% threshold)
    significant_indices = [
        i for i, v in enumerate(raw_vals) if abs(v) >= min_impact_threshold
    ]
    if not significant_indices:
        # Fallback to top 2 if all features are below threshold
        significant_indices = sorted(
            range(len(raw_vals)), key=lambda i: abs(raw_vals[i]), reverse=True
        )[:2]

    # Order significant features by absolute impact descending
    significant_indices.sort(key=lambda i: abs(raw_vals[i]), reverse=True)

    filtered_vals = np.array([raw_vals[i] for i in significant_indices])
    filtered_names = [clean_feature_names[i] for i in significant_indices]

    # Construct Explanation with data=None to suppress normalized numeric values on y-axis
    sample_explanation = shap.Explanation(
        values=filtered_vals,
        base_values=base_val,
        data=None,
        feature_names=filtered_names,
    )

    # Create Matplotlib Figure for Waterfall plot
    fig, ax = plt.subplots(figsize=(8, max(3.5, len(filtered_names) * 0.55 + 1.2)))
    plt.sca(ax)

    # Setting max_display equal to the number of filtered features prevents '+ X other features' row
    shap.plots.waterfall(
        sample_explanation,
        max_display=len(filtered_names),
        show=False,
    )

    # Strip default redundant title so it doesn't clash with Streamlit headers
    ax.set_title("")
    plt.title("")

    # Adjust Color Psychology: Green (#2ecc71) for positive, Red (#e74c3c) for negative
    green_rgba = mcolors.to_rgba("#2ecc71")
    red_rgba = mcolors.to_rgba("#e74c3c")

    for p in ax.patches:
        fc = p.get_facecolor()
        if fc[0] > fc[2]:  # Originally reddish in SHAP -> positive contributor
            p.set_facecolor(green_rgba)
        elif fc[2] > fc[0]:  # Originally bluish in SHAP -> negative contributor
            p.set_facecolor(red_rgba)

    for t in ax.texts:
        txt = t.get_text()
        if txt.startswith("+"):
            t.set_color("#27ae60")
        elif txt.startswith(("-", "\u2212")):
            t.set_color("#c0392b")

    # Simplify X-Axis Math Jargon: E[f(X)] -> Base Probability, f(x) -> Final Confidence
    for a in fig.axes:
        ticks = a.get_xticks()
        labels = [t.get_text() for t in a.get_xticklabels()]
        new_labels = []
        changed = False
        for lbl in labels:
            new_lbl = lbl
            if "E[f(X)]" in new_lbl:
                new_lbl = new_lbl.replace("$E[f(X)]$", "Base Probability").replace("E[f(X)]", "Base Probability")
                changed = True
            if "f(x)" in new_lbl:
                new_lbl = new_lbl.replace("$f(x)$", "Final Confidence").replace("f(x)", "Final Confidence")
                changed = True
            new_labels.append(new_lbl)
        if changed:
            a.set_xticks(ticks, new_labels)

    plt.tight_layout()

    # Rank features by absolute impact for text explanation
    contributions = []
    for i in significant_indices:
        contributions.append(
            {
                "feature": clean_feature_names[i],
                "raw_feature": raw_feature_names[i],
                "impact": float(raw_vals[i]),
            }
        )

    return fig, contributions



if __name__ == "__main__":
    train_and_evaluate()
