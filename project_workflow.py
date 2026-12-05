"""Reproducible analysis and model training for Project 6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
import sklearn


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "online_shoppers_intention.csv"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_BUNDLE_PATH = PROJECT_DIR / "models" / "model_bundle.joblib"
TARGET_COLUMN = "Revenue"
RANDOM_STATE = 42

INPUT_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

NUMERIC_INPUT_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

ENGINEERED_NUMERIC_FEATURES = [
    "TotalPages",
    "TotalBrowsingDuration",
    "AverageDurationPerPage",
    "ProductPageShare",
    "InformationPageShare",
]

MODEL_NUMERIC_FEATURES = NUMERIC_INPUT_FEATURES + ENGINEERED_NUMERIC_FEATURES
CLUSTER_FEATURES = [
    "Administrative",
    "Informational",
    "ProductRelated",
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "TotalPages",
    "TotalBrowsingDuration",
    "AverageDurationPerPage",
]

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CV_SCORING = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "accuracy": "accuracy",
}


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the original UCI CSV and verify that the expected columns exist."""
    data = pd.read_csv(path)
    expected = set(INPUT_FEATURES) | {TARGET_COLUMN}
    missing = expected.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return data[INPUT_FEATURES + [TARGET_COLUMN]].copy()


def summarize_data_quality(data: pd.DataFrame) -> dict[str, Any]:
    """Report missing data, duplicate inputs, target balance, and IQR outliers."""
    duplicated_inputs = data.duplicated(subset=INPUT_FEATURES, keep=False)
    conflicting_labels = (
        data.loc[duplicated_inputs]
        .groupby(INPUT_FEATURES, dropna=False)[TARGET_COLUMN]
        .nunique()
        .gt(1)
    )

    outlier_counts: dict[str, int] = {}
    for column in NUMERIC_INPUT_FEATURES:
        values = data[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_counts[column] = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())

    target_counts = data[TARGET_COLUMN].value_counts(dropna=False)
    return {
        "source_rows": int(len(data)),
        "missing_values_total": int(data.isna().sum().sum()),
        "missing_values_by_column": {
            str(column): int(count)
            for column, count in data.isna().sum().items()
            if count
        },
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "duplicate_input_rows_in_duplicate_groups": int(duplicated_inputs.sum()),
        "duplicate_input_rows_to_remove": int(data.duplicated(subset=INPUT_FEATURES).sum()),
        "duplicate_input_groups_with_conflicting_targets": int(conflicting_labels.sum()),
        "iqr_outlier_counts": outlier_counts,
        "target_counts": {str(key): int(value) for key, value in target_counts.items()},
        "target_purchase_rate": float((data[TARGET_COLUMN] == True).mean()),  # noqa: E712
    }


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize the target and remove repeated feature rows before splitting."""
    cleaned = data.dropna(subset=[TARGET_COLUMN]).copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(
        {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}
    )
    if cleaned[TARGET_COLUMN].isna().any():
        raise ValueError("Revenue contains values other than True/False or 1/0.")
    if cleaned[INPUT_FEATURES].isna().all(axis=1).any():
        raise ValueError("Dataset contains a row with no session feature values.")
    return cleaned.drop_duplicates(subset=INPUT_FEATURES, keep="first").reset_index(drop=True)


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add session totals and browsing-share features without using the target."""
    engineered = data.copy()
    for column in CATEGORICAL_FEATURES:
        engineered[column] = engineered[column].astype("string")

    engineered["TotalPages"] = (
        engineered["Administrative"] + engineered["Informational"] + engineered["ProductRelated"]
    )
    engineered["TotalBrowsingDuration"] = (
        engineered["Administrative_Duration"]
        + engineered["Informational_Duration"]
        + engineered["ProductRelated_Duration"]
    )
    engineered["AverageDurationPerPage"] = np.divide(
        engineered["TotalBrowsingDuration"],
        engineered["TotalPages"],
        out=np.zeros(len(engineered), dtype=float),
        where=engineered["TotalPages"].to_numpy() > 0,
    )
    page_denominator = engineered["TotalPages"].replace(0, np.nan)
    engineered["ProductPageShare"] = (
        engineered["ProductRelated"].div(page_denominator).fillna(0.0)
    )
    engineered["InformationPageShare"] = (
        (engineered["Administrative"] + engineered["Informational"])
        .div(page_denominator)
        .fillna(0.0)
    )
    return engineered


def make_cluster_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return log-transformed browsing features for distance-based clustering."""
    engineered = engineer_features(data)
    return np.log1p(engineered[CLUSTER_FEATURES].clip(lower=0))


def create_eda_visualizations(data: pd.DataFrame) -> list[tuple[str, plt.Figure, str]]:
    """Create ten meaningful plots, each paired with a data-derived interpretation."""
    figures: list[tuple[str, plt.Figure, str]] = []
    plot_data = data.copy()
    plot_data[TARGET_COLUMN] = plot_data[TARGET_COLUMN].astype(int)
    no_purchase = plot_data.loc[plot_data[TARGET_COLUMN] == 0]
    purchase = plot_data.loc[plot_data[TARGET_COLUMN] == 1]

    def add(title: str, fig: plt.Figure, caption: str) -> None:
        fig.tight_layout()
        figures.append((title, fig, caption))

    target_counts = plot_data[TARGET_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["No purchase", "Purchase"], target_counts.reindex([0, 1], fill_value=0))
    ax.set_title("Session outcome balance")
    ax.set_ylabel("Sessions")
    for bar, count in zip(bars, target_counts.reindex([0, 1], fill_value=0)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{count:,}", ha="center", va="bottom")
    add(
        "Outcome balance",
        fig,
        f"Purchases account for {plot_data[TARGET_COLUMN].mean():.1%} of cleaned sessions; "
        "the target is imbalanced, so accuracy alone is not an adequate model metric.",
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, group, color in [(0, no_purchase, "steelblue"), (1, purchase, "darkorange")]:
        ax.hist(np.log1p(group["ProductRelated"]), bins=35, alpha=0.55, label=f"Revenue={label}", color=color)
    ax.set_title("Product-related pages by outcome")
    ax.set_xlabel("log(1 + product-related pages)")
    ax.set_ylabel("Sessions")
    ax.legend()
    add(
        "Product browsing",
        fig,
        f"Median product-related pages are {no_purchase['ProductRelated'].median():.0f} for non-purchase "
        f"sessions and {purchase['ProductRelated'].median():.0f} for purchase sessions.",
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, group, color in [(0, no_purchase, "steelblue"), (1, purchase, "darkorange")]:
        ax.hist(
            np.log1p(group["ProductRelated_Duration"].clip(lower=0)),
            bins=35,
            alpha=0.55,
            label=f"Revenue={label}",
            color=color,
        )
    ax.set_title("Product-page time by outcome")
    ax.set_xlabel("log(1 + product-related seconds)")
    ax.set_ylabel("Sessions")
    ax.legend()
    add(
        "Browsing duration",
        fig,
        f"Median product-page time is {no_purchase['ProductRelated_Duration'].median():.0f} seconds "
        f"for non-purchase sessions and {purchase['ProductRelated_Duration'].median():.0f} seconds "
        "for purchase sessions.",
    )

    sample = plot_data.sample(min(3000, len(plot_data)), random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, color in [(0, "steelblue"), (1, "darkorange")]:
        group = sample.loc[sample[TARGET_COLUMN] == label]
        ax.scatter(group["BounceRates"], group["ExitRates"], s=12, alpha=0.35, label=f"Revenue={label}", c=color)
    ax.set_title("Bounce and exit rates")
    ax.set_xlabel("Bounce rate")
    ax.set_ylabel("Exit rate")
    ax.legend()
    corr = plot_data[["BounceRates", "ExitRates"]].corr().iloc[0, 1]
    add(
        "Bounce and exit rates",
        fig,
        f"Bounce and exit rates have a Pearson correlation of {corr:.2f}; their close relationship "
        "means they may carry overlapping information.",
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(
        [np.log1p(no_purchase["PageValues"]), np.log1p(purchase["PageValues"])],
        tick_labels=["No purchase", "Purchase"],
        showfliers=False,
    )
    ax.set_title("Page value by outcome")
    ax.set_ylabel("log(1 + PageValues)")
    add(
        "Page value",
        fig,
        f"Median PageValues are {no_purchase['PageValues'].median():.3g} for non-purchase sessions "
        f"and {purchase['PageValues'].median():.3g} for purchase sessions. PageValues is a potential "
        "timing/leakage risk and is tested separately in model evaluation.",
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(
        [np.log1p(no_purchase["ProductRelated"]), np.log1p(purchase["ProductRelated"])],
        tick_labels=["No purchase", "Purchase"],
        showfliers=False,
    )
    ax.set_title("Product-page counts by outcome")
    ax.set_ylabel("log(1 + ProductRelated)")
    add(
        "Product-page counts",
        fig,
        "The distributions show the spread of product-page browsing for each outcome; the difference "
        "in medians is shown in the product-browsing chart interpretation above.",
    )

    month_rates = plot_data.groupby("Month", observed=True)[TARGET_COLUMN].mean().reindex(
        [month for month in MONTH_ORDER if month in set(plot_data["Month"])]
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(month_rates.index, month_rates.values, color="teal")
    ax.set_title("Purchase rate by month")
    ax.set_ylabel("Purchase rate")
    ax.tick_params(axis="x", rotation=35)
    add(
        "Monthly conversion",
        fig,
        f"Observed purchase rates range from {month_rates.min():.1%} in {month_rates.idxmin()} "
        f"to {month_rates.max():.1%} in {month_rates.idxmax()}; this is descriptive and may reflect "
        "seasonality or sample composition.",
    )

    visitor_rates = plot_data.groupby("VisitorType", observed=True)[TARGET_COLUMN].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(visitor_rates.index, visitor_rates["mean"], color="slateblue")
    ax.set_title("Purchase rate by visitor type")
    ax.set_ylabel("Purchase rate")
    ax.tick_params(axis="x", rotation=20)
    visitor_sentence = "; ".join(
        f"{name}: {row['mean']:.1%} (n={int(row['count']):,})"
        for name, row in visitor_rates.iterrows()
    )
    add(
        "Visitor type",
        fig,
        f"Observed purchase rates by visitor type are {visitor_sentence}. These group rates are not "
        "causal effects.",
    )

    weekend_rates = plot_data.groupby("Weekend", observed=True)[TARGET_COLUMN].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Weekend" if value else "Weekday" for value in weekend_rates.index]
    ax.bar(labels, weekend_rates["mean"], color="darkcyan")
    ax.set_title("Purchase rate by day type")
    ax.set_ylabel("Purchase rate")
    weekend_sentence = "; ".join(
        f"{'weekend' if bool(name) else 'weekday'}: {row['mean']:.1%} (n={int(row['count']):,})"
        for name, row in weekend_rates.iterrows()
    )
    add("Weekend behavior", fig, f"Observed purchase rates are {weekend_sentence}.")

    corr_columns = NUMERIC_INPUT_FEATURES + [TARGET_COLUMN]
    correlation = plot_data[corr_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_columns)), corr_columns, rotation=90)
    ax.set_yticks(range(len(corr_columns)), corr_columns)
    ax.set_title("Numeric feature and target correlations")
    fig.colorbar(image, ax=ax, shrink=0.8)
    target_corr = correlation[TARGET_COLUMN].drop(TARGET_COLUMN).abs().sort_values(ascending=False)
    top_correlations = ", ".join(
        f"{name} ({correlation.loc[name, TARGET_COLUMN]:+.2f})"
        for name in target_corr.head(3).index
    )
    add(
        "Correlation heatmap",
        fig,
        f"The largest absolute linear correlations with Revenue are {top_correlations}. Correlation "
        "does not establish causation, and nonlinear relationships may not appear strongly here.",
    )

    return figures


def _make_preprocessor(excluded_features: tuple[str, ...] = ()) -> ColumnTransformer:
    numeric_features = [
        column for column in MODEL_NUMERIC_FEATURES if column not in excluded_features
    ]
    categorical_features = [
        column for column in CATEGORICAL_FEATURES if column not in excluded_features
    ]
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def _make_model(
    classifier: Any,
    select_features: bool = False,
    excluded_features: tuple[str, ...] = (),
) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("preprocess", _make_preprocessor(excluded_features))
    ]
    if select_features:
        steps.append(
            (
                "select",
                SelectFromModel(
                    ExtraTreesClassifier(
                        n_estimators=120,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                    threshold="median",
                ),
            )
        )
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def _classification_metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def _positive_probability(estimator: Any, features: pd.DataFrame) -> np.ndarray:
    class_index = list(estimator.classes_).index(1)
    return estimator.predict_proba(features)[:, class_index]


def train_and_evaluate(data: pd.DataFrame) -> dict[str, Any]:
    """Compare classifiers, tune a forest, select a threshold, and evaluate once on holdout."""
    X = engineer_features(data[INPUT_FEATURES])
    y = data[TARGET_COLUMN].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    candidates: dict[str, Pipeline] = {
        "Dummy baseline": _make_model(DummyClassifier(strategy="prior")),
        "Logistic regression": _make_model(
            LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE)
        ),
        "Decision tree": _make_model(
            DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=12,
                min_samples_leaf=8,
                random_state=RANDOM_STATE,
            )
        ),
        "Random forest": _make_model(
            RandomForestClassifier(
                n_estimators=180,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
        ),
        "Logistic regression without PageValues": _make_model(
            LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE),
            excluded_features=("PageValues",),
        ),
        "Random forest without PageValues": _make_model(
            RandomForestClassifier(
                n_estimators=180,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            excluded_features=("PageValues",),
        ),
        "Logistic regression with feature selection": _make_model(
            LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE),
            select_features=True,
        ),
    }

    cv_rows: list[dict[str, Any]] = []
    for name, estimator in candidates.items():
        scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=CV_SCORING,
            n_jobs=1,
            error_score="raise",
        )
        row: dict[str, Any] = {"model": name}
        for metric in CV_SCORING:
            row[f"{metric}_mean"] = float(np.mean(scores[f"test_{metric}"]))
            row[f"{metric}_std"] = float(np.std(scores[f"test_{metric}"]))
        cv_rows.append(row)

    forest_search = RandomizedSearchCV(
        estimator=_make_model(
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
        ),
        param_distributions={
            "classifier__n_estimators": [120, 200],
            "classifier__max_depth": [None, 16, 28],
            "classifier__min_samples_leaf": [1, 3, 7],
            "classifier__max_features": ["sqrt", 0.8],
            "classifier__class_weight": [None, "balanced_subsample"],
        },
        n_iter=4,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    forest_search.fit(X_train, y_train)
    candidates["Tuned random forest"] = forest_search.best_estimator_
    cv_rows.append(
        {
            "model": "Tuned random forest",
            "average_precision_mean": float(forest_search.best_score_),
            "average_precision_std": np.nan,
            "roc_auc_mean": np.nan,
            "roc_auc_std": np.nan,
            "precision_mean": np.nan,
            "precision_std": np.nan,
            "recall_mean": np.nan,
            "recall_std": np.nan,
            "f1_mean": np.nan,
            "f1_std": np.nan,
            "accuracy_mean": np.nan,
            "accuracy_std": np.nan,
        }
    )
    cv_comparison = pd.DataFrame(cv_rows).sort_values("average_precision_mean", ascending=False)

    # Select the model using training-only cross-validation; keep the test set untouched.
    selected_name = str(cv_comparison.iloc[0]["model"])
    selected_model = candidates[selected_name]

    oof_probability_matrix = cross_val_predict(
        selected_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )
    positive_index = list(selected_model.classes_).index(1) if hasattr(selected_model, "classes_") else 1
    oof_probabilities = oof_probability_matrix[:, positive_index]
    precision, recall, thresholds = precision_recall_curve(y_train, oof_probabilities)
    f1_values = (2 * precision[:-1] * recall[:-1]) / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    selected_threshold = float(thresholds[int(np.argmax(f1_values))]) if len(thresholds) else 0.5

    test_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    for name, estimator in candidates.items():
        fitted = estimator.fit(X_train, y_train)
        fitted_models[name] = fitted
        probabilities = _positive_probability(fitted, X_test)
        row = {"model": name, **_classification_metrics(y_test, probabilities, 0.5)}
        test_rows.append(row)
    test_comparison = pd.DataFrame(test_rows).sort_values("pr_auc", ascending=False)

    final_model = fitted_models[selected_name]
    selected_probabilities = _positive_probability(final_model, X_test)
    selected_threshold_metrics = _classification_metrics(
        y_test,
        selected_probabilities,
        selected_threshold,
    )
    selected_threshold_metrics["model"] = selected_name

    importance_sample = X_test.sample(min(600, len(X_test)), random_state=RANDOM_STATE)
    importance_targets = y_test.loc[importance_sample.index]
    importance = permutation_importance(
        final_model,
        importance_sample,
        importance_targets,
        scoring="average_precision",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    feature_importance = (
        pd.DataFrame(
            {
                "feature": importance_sample.columns,
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model": final_model,
        "model_name": selected_name,
        "selected_threshold": selected_threshold,
        "selected_threshold_metrics": selected_threshold_metrics,
        "cv_comparison": cv_comparison.reset_index(drop=True),
        "test_comparison": test_comparison.reset_index(drop=True),
        "feature_importance": feature_importance,
        "confusion_matrix": confusion_matrix(
            y_test,
            (selected_probabilities >= selected_threshold).astype(int),
            labels=[0, 1],
        ),
        "holdout_size": int(len(y_test)),
        "holdout_purchase_rate": float(y_test.mean()),
        "best_forest_parameters": forest_search.best_params_,
        "features": X.columns.tolist(),
        "test_indexes": X_test.index.tolist(),
        "test_labels": y_test.to_numpy(),
        "test_probabilities": selected_probabilities,
    }


def train_segments(data: pd.DataFrame) -> dict[str, Any]:
    """Select a cluster count by silhouette score and summarize session groups."""
    cluster_data = make_cluster_features(data[INPUT_FEATURES])
    sample = cluster_data.sample(min(2500, len(cluster_data)), random_state=RANDOM_STATE)
    scaled_sample = StandardScaler().fit_transform(sample)

    selection_rows: list[dict[str, float | int]] = []
    for cluster_count in range(2, 7):
        clusterer = KMeans(
            n_clusters=cluster_count,
            n_init=15,
            random_state=RANDOM_STATE,
        )
        labels = clusterer.fit_predict(scaled_sample)
        selection_rows.append(
            {
                "clusters": cluster_count,
                "inertia": float(clusterer.inertia_),
                "silhouette": float(silhouette_score(scaled_sample, labels)),
            }
        )
    cluster_selection = pd.DataFrame(selection_rows).sort_values("clusters")
    best_count = int(
        cluster_selection.loc[cluster_selection["silhouette"].idxmax(), "clusters"]
    )

    cluster_model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "kmeans",
                KMeans(
                    n_clusters=best_count,
                    n_init=20,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    cluster_model.fit(cluster_data)
    labels = cluster_model.predict(cluster_data)
    profile_data = engineer_features(data[INPUT_FEATURES]).copy()
    profile_data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int).to_numpy()
    profile_data["Segment"] = labels
    segment_profiles = (
        profile_data.groupby("Segment", observed=True)
        .agg(
            Sessions=(TARGET_COLUMN, "size"),
            ObservedPurchaseRate=(TARGET_COLUMN, "mean"),
            MedianProductPages=("ProductRelated", "median"),
            MedianTotalPages=("TotalPages", "median"),
            MedianPageValues=("PageValues", "median"),
            MeanBounceRate=("BounceRates", "mean"),
            MeanExitRate=("ExitRates", "mean"),
            MedianBrowsingDuration=("TotalBrowsingDuration", "median"),
        )
        .reset_index()
    )
    segment_profiles["SessionShare"] = segment_profiles["Sessions"] / len(profile_data)

    return {
        "model": cluster_model,
        "cluster_selection": cluster_selection.reset_index(drop=True),
        "segment_profiles": segment_profiles,
        "labels": labels,
        "selected_cluster_count": best_count,
        "cluster_features": CLUSTER_FEATURES,
    }


def _input_metadata(data: pd.DataFrame) -> dict[str, Any]:
    numeric_defaults = data[NUMERIC_INPUT_FEATURES].median().to_dict()
    categorical_defaults: dict[str, Any] = {}
    category_choices: dict[str, list[Any]] = {}
    for column in CATEGORICAL_FEATURES:
        mode = data[column].mode(dropna=True)
        categorical_defaults[column] = mode.iloc[0] if not mode.empty else data[column].dropna().iloc[0]
        choices = data[column].dropna().unique().tolist()
        if column == "Month":
            choices = [value for value in MONTH_ORDER if value in choices]
        elif column not in {"VisitorType", "Weekend"}:
            choices = sorted(choices)
        else:
            choices = sorted(choices, key=str)
        category_choices[column] = [
            value.item() if hasattr(value, "item") else value for value in choices
        ]

    feature_defaults = {**numeric_defaults, **categorical_defaults}
    feature_bounds = {
        column: [
            float(data[column].quantile(0.01)),
            float(data[column].quantile(0.99)),
        ]
        for column in NUMERIC_INPUT_FEATURES
    }
    feature_defaults = {
        key: value.item() if hasattr(value, "item") else value
        for key, value in feature_defaults.items()
    }
    return {
        "features_list": INPUT_FEATURES,
        "feature_defaults": feature_defaults,
        "feature_bounds": feature_bounds,
        "category_choices": category_choices,
    }


def _make_insights(
    data: pd.DataFrame,
    quality: dict[str, Any],
    trained: dict[str, Any],
    segments: dict[str, Any],
) -> list[str]:
    month_rates = data.groupby("Month", observed=True)[TARGET_COLUMN].mean()
    visitor_rates = data.groupby("VisitorType", observed=True)[TARGET_COLUMN].mean()
    page_value_medians = data.groupby(TARGET_COLUMN, observed=True)["PageValues"].median()
    top_features = trained["feature_importance"].head(3)["feature"].tolist()
    best_segment = segments["segment_profiles"].sort_values(
        "ObservedPurchaseRate", ascending=False
    ).iloc[0]
    selected_metrics = trained["selected_threshold_metrics"]
    forest_rows = trained["test_comparison"].set_index("model")
    forest_with_page_value = forest_rows.loc["Random forest", "pr_auc"]
    forest_without_page_value = forest_rows.loc["Random forest without PageValues", "pr_auc"]
    return [
        (
            f"The cleaned dataset contains {len(data):,} sessions and "
            f"{data[TARGET_COLUMN].mean():.1%} purchases. Use precision-recall metrics and "
            "stratified evaluation rather than accuracy alone when comparing classifiers."
        ),
        (
            f"Observed monthly purchase rates range from {month_rates.min():.1%} "
            f"({month_rates.idxmin()}) to {month_rates.max():.1%} ({month_rates.idxmax()}); "
            "campaign planning can account for this difference, but the observational pattern "
            "does not prove a seasonal cause."
        ),
        (
            "Visitor-type purchase rates: "
            + ", ".join(f"{name} {rate:.1%}" for name, rate in visitor_rates.items())
            + ". Use these as descriptive group comparisons, not as causal effects."
        ),
        (
            f"Median PageValues are {page_value_medians.get(0, float('nan')):.3g} for non-purchase "
            f"sessions and {page_value_medians.get(1, float('nan')):.3g} for purchase sessions. "
            "Because this metric may depend on pages visited late in a session, use the "
            "with/without ablation and verify its availability at scoring time before deployment."
        ),
        (
            f"On the holdout set, the fixed random-forest PR-AUC is {forest_with_page_value:.3f} "
            f"with PageValues and {forest_without_page_value:.3f} without it. Choose the production "
            "feature set based on when a prediction is intended to be made, not only on the higher score."
        ),
        (
            f"Training-only cross-validation selected {trained['model_name']}; its holdout "
            f"PR-AUC is {test_metric(trained, 'pr_auc'):.3f} and its holdout ROC-AUC is "
            f"{test_metric(trained, 'roc_auc'):.3f}. At the threshold selected from training "
            f"out-of-fold predictions, purchase recall is {selected_metrics['recall']:.1%}."
        ),
        (
            f"Top permutation-importance features are {', '.join(top_features)}. Prioritize "
            "these for UX hypotheses, then validate any changes with a controlled experiment."
        ),
        (
            f"Cluster {int(best_segment['Segment'])} has the highest observed segment purchase "
            f"rate ({best_segment['ObservedPurchaseRate']:.1%}) among "
            f"{int(segments['selected_cluster_count'])} segments. Compare its browsing profile "
            "with other groups when tailoring analysis; segment membership is not a purchase guarantee."
        ),
        (
            f"Identical feature rows occurred {quality['duplicate_input_rows_to_remove']:,} times "
            "beyond their first occurrence and had no conflicting labels. They were deduplicated "
            "before the train/test split to avoid identical examples appearing in both partitions."
        ),
    ]


def _markdown_table(data: pd.DataFrame, float_format: str = ".3f") -> str:
    headers = [str(column) for column in data.columns]
    rows = []
    for row in data.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)) and np.isfinite(value):
                cells.append(format(float(value), float_format))
            else:
                cells.append(str(value).replace("|", "\\|"))
        rows.append(cells)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def test_metric(trained: dict[str, Any], metric: str) -> float:
    """Read a metric for the CV-selected model from the holdout comparison table."""
    row = trained["test_comparison"].loc[
        trained["test_comparison"]["model"] == trained["model_name"]
    ]
    return float(row.iloc[0][metric])


def _save_results(
    data_quality: dict[str, Any],
    figures: list[tuple[str, plt.Figure, str]],
    trained: dict[str, Any],
    segments: dict[str, Any],
    insights: list[str],
    data: pd.DataFrame,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    figure_dir = RESULTS_DIR / "eda"
    figure_dir.mkdir(parents=True, exist_ok=True)

    (RESULTS_DIR / "data_quality.json").write_text(
        json.dumps(data_quality, indent=2),
        encoding="utf-8",
    )
    trained["cv_comparison"].to_csv(RESULTS_DIR / "cross_validation_comparison.csv", index=False)
    trained["test_comparison"].to_csv(RESULTS_DIR / "holdout_model_comparison.csv", index=False)
    trained["feature_importance"].to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    segments["cluster_selection"].to_csv(RESULTS_DIR / "cluster_selection.csv", index=False)
    segments["segment_profiles"].to_csv(RESULTS_DIR / "segment_profiles.csv", index=False)
    pd.DataFrame(
        [trained["selected_threshold_metrics"]]
    ).to_csv(RESULTS_DIR / "selected_threshold_metrics.csv", index=False)

    for index, (title, figure, _caption) in enumerate(figures, start=1):
        filename = f"{index:02d}_{title.lower().replace(' ', '_').replace('&', 'and')}.png"
        figure.savefig(figure_dir / filename, dpi=140, bbox_inches="tight")

    metadata = _input_metadata(data)
    bundle = {
        "model": trained["model"],
        "model_name": trained["model_name"],
        "purchase_threshold": trained["selected_threshold"],
        "model_metrics": trained["selected_threshold_metrics"],
        "cluster_model": segments["model"],
        "segment_profiles": segments["segment_profiles"].to_dict(orient="records"),
        "cluster_features": segments["cluster_features"],
        "numeric_input_features": NUMERIC_INPUT_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "engineered_numeric_features": ENGINEERED_NUMERIC_FEATURES,
        "sklearn_version": sklearn.__version__,
        **metadata,
    }
    MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    positive_rate = data[TARGET_COLUMN].mean()
    month_rates = data.groupby("Month", observed=True)[TARGET_COLUMN].mean()
    visitor_rates = data.groupby("VisitorType", observed=True)[TARGET_COLUMN].mean()
    page_value_medians = data.groupby(TARGET_COLUMN, observed=True)["PageValues"].median()
    top_features = trained["feature_importance"].head(5)
    feature_descriptions = {
        "Administrative": "Administrative pages viewed",
        "Administrative_Duration": "Time on administrative pages, seconds",
        "Informational": "Informational pages viewed",
        "Informational_Duration": "Time on informational pages, seconds",
        "ProductRelated": "Product-related pages viewed",
        "ProductRelated_Duration": "Time on product-related pages, seconds",
        "BounceRates": "Session bounce-rate measure",
        "ExitRates": "Session exit-rate measure",
        "PageValues": "Analytics page-value measure",
        "SpecialDay": "Proximity to a special shopping day",
        "Month": "Month of the session",
        "OperatingSystems": "Operating-system category code",
        "Browser": "Browser category code",
        "Region": "Region category code",
        "TrafficType": "Traffic-source category code",
        "VisitorType": "New, returning, or other visitor",
        "Weekend": "Whether the session was on a weekend",
        "Revenue": "Target: whether the session ended with a purchase",
    }
    data_dictionary = pd.DataFrame(
        [
            {
                "attribute": column,
                "role": "target" if column == TARGET_COLUMN else "input",
                "data_type": (
                    "boolean"
                    if column == TARGET_COLUMN or column == "Weekend"
                    else "categorical"
                    if column in CATEGORICAL_FEATURES
                    else "numeric"
                ),
                "description": feature_descriptions[column],
            }
            for column in INPUT_FEATURES + [TARGET_COLUMN]
        ]
    )
    page_value_ablation = trained["test_comparison"].loc[
        trained["test_comparison"]["model"].isin(
            ["Random forest", "Random forest without PageValues"]
        ),
        ["model", "pr_auc", "roc_auc", "precision", "recall", "f1"],
    ]
    report_lines = [
        "# Project 6: E-Commerce Purchase Prediction & Behavior Mining",
        "",
        "## Dataset and preparation",
        "",
        "Source: UCI Online Shoppers Purchasing Intention Dataset "
        "([dataset page](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), "
        "[DOI 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q)); licensed under CC BY 4.0.",
        f"- Each row represents a browser session. The source has {data_quality['source_rows']:,} "
        f"sessions and {len(INPUT_FEATURES)} input attributes; {len(data):,} sessions remain after cleaning.",
        f"- The Revenue target is binary; the positive purchase class represents {positive_rate:.1%} "
        "of cleaned sessions.",
        "",
        _markdown_table(data_dictionary),
        "",
        f"- Missing values in the source: {data_quality['missing_values_total']:,}.",
        f"- Repeated input rows removed before splitting: {data_quality['duplicate_input_rows_to_remove']:,}.",
        "- Repeated input rows had no conflicting Revenue labels; exact feature duplicates were "
        "removed before splitting to prevent identical inputs crossing partitions.",
        "- IQR outliers were counted and inspected, not deleted: large page counts and durations "
        "are plausible session behavior. Numeric features are imputed/scaled inside each training fold; "
        "categorical attributes are mode-imputed and one-hot encoded inside each fold.",
        "- Engineered total pages, total browsing duration, average duration per page, and page-share features.",
        "- Class weights are used for the supervised classifiers; synthetic oversampling is avoided "
        "so generated examples cannot cross validation boundaries.",
        "- A stratified 80/20 split is used; preprocessing and selection are fitted only on training data.",
        "",
        "## Exploratory analysis",
        "",
    ]
    report_lines.extend(f"- **{title}:** {caption}" for title, _figure, caption in figures)
    report_lines.extend(
        [
            "",
            "## Model comparison and evaluation",
            "",
            f"Training-only cross-validation selected **{trained['model_name']}** by average precision.",
            f"Best random-forest search parameters: `{trained['best_forest_parameters']}`.",
            "",
            "Holdout results at a 0.5 threshold:",
            "",
            _markdown_table(trained["test_comparison"]),
            "",
            f"Selected model threshold from out-of-fold training predictions: "
            f"{trained['selected_threshold']:.3f}.",
            "",
            "Selected-threshold holdout metrics:",
            "",
            _markdown_table(pd.DataFrame([trained["selected_threshold_metrics"]])),
            "",
            "Confusion matrix at the selected threshold (rows=true class [no purchase, purchase], "
            "columns=predicted class [no purchase, purchase]):",
            "",
            f"`{trained['confusion_matrix'].tolist()}`",
            "",
            "Top held-out permutation importance features:",
            "",
            _markdown_table(top_features, float_format=".4f"),
            "",
            "The feature-selection logistic regression is compared against the full-feature logistic "
            "regression in the CV and holdout comparison tables.",
            "",
            "PageValues timing-risk ablation on the holdout set:",
            "",
            _markdown_table(page_value_ablation),
            "",
            "PageValues may not be available until late in a session. The ablation quantifies its "
            "predictive contribution; deploy only features available at the intended decision time.",
            "",
            "## Session segments",
            "",
            f"Selected {segments['selected_cluster_count']} clusters using the highest silhouette score "
            "among k=2..6 on a reproducible sample. Profiles include browsing behavior and observed "
            "purchase rate; revenue is not used to fit the clusters.",
            "",
            _markdown_table(segments["cluster_selection"]),
            "",
            _markdown_table(segments["segment_profiles"]),
            "",
            "## Evidence-based findings",
            "",
        ]
    )
    report_lines.extend(f"{index}. {insight}" for index, insight in enumerate(insights, start=1))
    report_lines.extend(
        [
            "",
            "## Limitations and prioritized future work",
            "",
            "1. **Potential late-session information in PageValues (high impact, feasible).** "
            "The holdout ablation is included above, but the dataset does not establish exactly when "
            "the field becomes available operationally. Confirm scoring-time availability, then train "
            "on features available at that point and compare PR-AUC, purchase recall, and calibration.",
            "2. **Historical and limited session-level data (high impact, medium feasibility).** "
            "The 2018 dataset is not a live population and lacks longitudinal user identifiers. "
            "Evaluate on newer sessions with a chronological and user-grouped split; report PR-AUC, "
            "calibration, and performance by month and visitor type.",
            "3. **No production monitoring or online feedback (medium impact, feasible).** "
            "Add privacy-conscious monitoring for input distributions, prediction rates, latency, and "
            "delayed labels. Test alerts with simulated drift and compare monthly PR-AUC/calibration "
            "against the deployment baseline.",
            "4. **Manual single-session interaction only (medium impact, medium feasibility).** "
            "Add validated CSV batch scoring and aggregate segment summaries; test with known rows, "
            "invalid files, and throughput/latency targets.",
            "5. **Threshold is tuned for F1, not business costs (high impact, medium feasibility).** "
            "Choose a threshold using explicit false-positive and missed-purchase costs, then validate "
            "the resulting precision/recall trade-off with stakeholders and a prospective test.",
            "",
            "## Reproducibility",
            "",
            f"Random seed: {RANDOM_STATE}. Python scikit-learn version: {sklearn.__version__}.",
            "Run `python project_workflow.py` or execute `Project_6_Analysis.ipynb` from the project root.",
            "This analysis is observational; segment and feature relationships do not establish causality.",
        ]
    )
    (RESULTS_DIR / "project_6_summary.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )


def run_complete_workflow() -> dict[str, Any]:
    """Run data checks, EDA, supervised learning, clustering, and artifact export."""
    raw_data = load_dataset()
    data_quality = summarize_data_quality(raw_data)
    data = clean_dataset(raw_data)
    data_quality["rows_after_cleaning"] = int(len(data))
    data_quality["rows_removed_for_duplicate_inputs"] = int(len(raw_data) - len(data))

    figures = create_eda_visualizations(data)
    trained = train_and_evaluate(data)
    segments = train_segments(data)
    insights = _make_insights(data, data_quality, trained, segments)
    _save_results(data_quality, figures, trained, segments, insights, data)

    return {
        "data": data,
        "data_quality": data_quality,
        "eda_figures": figures,
        "training": trained,
        "segments": segments,
        "insights": insights,
        "model_bundle_path": MODEL_BUNDLE_PATH,
        "results_dir": RESULTS_DIR,
    }


if __name__ == "__main__":
    workflow = run_complete_workflow()
    print("Data quality:", json.dumps(workflow["data_quality"], indent=2))
    print("\nCross-validation comparison:\n", workflow["training"]["cv_comparison"].to_string(index=False))
    print("\nHoldout comparison:\n", workflow["training"]["test_comparison"].to_string(index=False))
    print("\nSegment profiles:\n", workflow["segments"]["segment_profiles"].to_string(index=False))
    print("\nEvidence-based findings:")
    for item in workflow["insights"]:
        print("-", item)
    print(f"\nModel bundle saved to {workflow['model_bundle_path']}")
    print(f"Report and result tables saved to {workflow['results_dir']}")
