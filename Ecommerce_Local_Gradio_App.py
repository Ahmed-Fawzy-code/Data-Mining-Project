"""Run the local e-commerce purchase prediction Gradio application.

Install dependencies with ``python -m pip install -r requirements.txt``, then run:
``python Ecommerce_Local_Gradio_App.py``
"""

from pathlib import Path
import os
from typing import Any

import gradio as gr
from huggingface_hub import hf_hub_download
import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
HF_MODEL_REPO_ID = "Foozer/ecommerce-purchase-model"
LOCAL_MODEL = BASE_DIR / "models" / "model_bundle.joblib"

print("Project directory:", BASE_DIR)
if LOCAL_MODEL.exists():
    model_path = str(LOCAL_MODEL)
    print("Loading local model bundle:", model_path)
else:
    print(f"Local model bundle not found; downloading from {HF_MODEL_REPO_ID}.")
    model_path = hf_hub_download(
        repo_id=HF_MODEL_REPO_ID,
        filename="model_bundle.joblib",
        repo_type="model",
    )

bundle: dict[str, Any] = joblib.load(model_path)

required_bundle_keys = {
    "model",
    "scaler",
    "features_list",
    "numerical_cols",
    "months_ordered",
    "visitor_types",
    "feature_defaults",
}
missing_keys = required_bundle_keys.difference(bundle)
if missing_keys:
    raise KeyError(f"The model bundle is missing required keys: {sorted(missing_keys)}")

model = bundle["model"]
scaler = bundle["scaler"]
kmeans = bundle.get("kmeans")
features_list = list(bundle["features_list"])
numerical_cols = list(bundle["numerical_cols"])
months_ordered = list(bundle["months_ordered"])
visitor_types = list(bundle["visitor_types"])
category_choices = bundle.get("category_choices", {})
feature_defaults = bundle["feature_defaults"]
feature_bounds = bundle.get("feature_bounds", {})

required_features = set(features_list)
preprocessable_features = set(numerical_cols) | {"Month", "VisitorType", "Weekend"}
if not required_features.issubset(preprocessable_features):
    raise ValueError(
        "The model bundle's feature metadata is inconsistent. "
        "Features without configured preprocessing: "
        f"{sorted(required_features - preprocessable_features)}"
    )

print("Model loaded successfully.")
print("Model class:", type(model).__name__)
print("Number of input features:", len(features_list))
print("Scikit-learn version in this environment:", sklearn.__version__)
print("Scikit-learn version recorded in Colab:", bundle.get("sklearn_version", "not recorded"))
print("Features:", features_list)


def make_input_components() -> list:
    components = []
    for col in features_list:
        if col == "Month":
            if not months_ordered:
                raise ValueError("No Month categories were saved in the model bundle.")
            default = "May" if "May" in months_ordered else months_ordered[0]
            components.append(gr.Dropdown(choices=months_ordered, value=default, label="Month"))
        elif col == "VisitorType":
            if not visitor_types:
                raise ValueError("No VisitorType categories were saved in the model bundle.")
            default = "Returning_Visitor" if "Returning_Visitor" in visitor_types else visitor_types[0]
            components.append(gr.Dropdown(choices=visitor_types, value=default, label="Visitor type"))
        elif col == "Weekend":
            components.append(gr.Checkbox(value=False, label="Weekend session"))
        elif col in category_choices:
            choices = category_choices[col]
            if not choices:
                raise ValueError(f"No category options were saved for {col}.")
            components.append(
                gr.Dropdown(choices=choices, value=choices[0], label=f"{col} (category code)")
            )
        elif col in feature_defaults:
            default = float(feature_defaults[col])
            bounds = feature_bounds.get(col, [default, default])
            low, high = float(bounds[0]), float(bounds[1])
            if col in {"PageValues", "BounceRates", "ExitRates", "SpecialDay"} and high > low:
                components.append(
                    gr.Slider(
                        minimum=low,
                        maximum=high,
                        value=min(max(default, low), high),
                        label=col,
                    )
                )
            else:
                components.append(gr.Number(value=default, label=col))
        else:
            raise ValueError(f"No input component configured for feature: {col}")
    return components


def predict_purchase(*args):
    try:
        if len(args) != len(features_list):
            raise ValueError(f"Expected {len(features_list)} inputs, received {len(args)}.")

        row = dict(zip(features_list, args))

        for col in numerical_cols:
            value = row.get(col)
            if value is None or pd.isna(value):
                row[col] = float(feature_defaults[col])
            row[col] = float(row[col])
            if not np.isfinite(row[col]):
                raise ValueError(f"{col} must be a finite number.")

        if row["Month"] not in months_ordered:
            raise ValueError("Please select a valid month.")
        if row["VisitorType"] not in visitor_types:
            raise ValueError("Please select a valid visitor type.")

        row["Month"] = months_ordered.index(row["Month"])
        row["VisitorType"] = visitor_types.index(row["VisitorType"])
        row["Weekend"] = 1 if bool(row["Weekend"]) else 0

        input_df = pd.DataFrame([[row[col] for col in features_list]], columns=features_list)
        input_scaled = input_df.copy()
        input_scaled[numerical_cols] = scaler.transform(input_scaled[numerical_cols])

        probabilities = model.predict_proba(input_scaled)[0]
        classes = list(model.classes_)
        if 0 not in classes or 1 not in classes:
            raise ValueError(f"Expected binary model classes 0 and 1, got {classes}.")

        purchase_probability = float(probabilities[classes.index(1)])
        no_purchase_probability = float(probabilities[classes.index(0)])
        prediction = int(model.predict(input_scaled)[0])

        fig, ax = plt.subplots(figsize=(7, 2.6))
        labels = ["No purchase", "Purchase"]
        values = [no_purchase_probability, purchase_probability]
        bars = ax.barh(labels, values)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Model-estimated probability")
        ax.set_title("Purchase prediction")
        for bar, value in zip(bars, values):
            ax.text(
                min(value + 0.015, 0.88),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1%}",
                va="center",
            )
        fig.tight_layout()

        outcome = "Purchase predicted" if prediction == 1 else "No purchase predicted"
        explanation = (
            f"### {outcome}\n\n"
            f"**Estimated purchase probability:** {purchase_probability:.2%}\n\n"
            f"**Estimated no-purchase probability:** {no_purchase_probability:.2%}\n\n"
            "These are model estimates based on the supplied session attributes. "
            "They are not guarantees and do not establish that changing an input "
            "will cause a visitor to purchase."
        )
        return fig, explanation

    except Exception as exc:
        return None, f"**Could not generate a prediction:** `{exc}`"


interface = gr.Interface(
    fn=predict_purchase,
    inputs=make_input_components(),
    outputs=[
        gr.Plot(label="Prediction probabilities"),
        gr.Markdown(label="Prediction explanation"),
    ],
    title="E-Commerce Purchase Prediction",
    description=(
        "Enter a visitor session's characteristics to obtain a prediction from "
        "the Random Forest model trained in the Colab notebook."
    ),
)

print("Gradio interface is ready.")


if __name__ == "__main__":
    port_value = os.environ.get("PORT")
    port = int(port_value) if port_value else None
    interface.launch(
        inline=False,
        inbrowser=False,
        share=False,
        server_name="0.0.0.0" if port is not None else "127.0.0.1",
        server_port=port,
        show_error=True,
        theme=gr.themes.Ocean(),
        ssr_mode=False,
        root_path=os.environ.get("GRADIO_ROOT_PATH", ""),
        strict_cors=False,
    )