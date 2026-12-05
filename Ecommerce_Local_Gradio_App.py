"""Run the e-commerce purchase prediction and visitor-segmentation app."""

import os
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from project_workflow import (
    CATEGORICAL_FEATURES,
    INPUT_FEATURES,
    NUMERIC_INPUT_FEATURES,
    engineer_features,
    make_cluster_features,
)


# Load the trained prediction and clustering pipelines produced by project_workflow.py.
BASE_DIR = Path(__file__).resolve().parent
MODEL_BUNDLE_PATH = BASE_DIR / "models" / "model_bundle.joblib"
if not MODEL_BUNDLE_PATH.is_file():
    raise FileNotFoundError(
        f"Model bundle not found: {MODEL_BUNDLE_PATH}. Run `python project_workflow.py` first."
    )

bundle: dict[str, Any] = joblib.load(MODEL_BUNDLE_PATH)
required_bundle_keys = {
    "model",
    "cluster_model",
    "purchase_threshold",
    "features_list",
    "feature_defaults",
    "feature_bounds",
    "category_choices",
    "segment_profiles",
    "model_name",
    "model_metrics",
}
missing_keys = required_bundle_keys.difference(bundle)
if missing_keys:
    raise KeyError(
        "The model bundle is incomplete. Run `python project_workflow.py` to rebuild it. "
        f"Missing keys: {sorted(missing_keys)}"
    )

model = bundle["model"]
cluster_model = bundle["cluster_model"]
purchase_threshold = float(bundle["purchase_threshold"])
features_list = list(bundle["features_list"])
feature_defaults = bundle["feature_defaults"]
feature_bounds = bundle["feature_bounds"]
category_choices = bundle["category_choices"]
segment_profiles = pd.DataFrame(bundle["segment_profiles"]).set_index("Segment")

if features_list != INPUT_FEATURES:
    raise ValueError("The model bundle input features do not match the application.")

DISPLAY_LABELS = {
    "Administrative": "Administrative pages",
    "Administrative_Duration": "Administrative time (sec)",
    "Informational": "Informational pages",
    "Informational_Duration": "Informational time (sec)",
    "ProductRelated": "Product pages",
    "ProductRelated_Duration": "Product time (sec)",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
    "PageValues": "Page value",
    "SpecialDay": "Special-day proximity",
    "Month": "Session month",
    "OperatingSystems": "Operating system",
    "Browser": "Browser",
    "Region": "Region",
    "TrafficType": "Traffic type",
    "VisitorType": "Visitor type",
    "Weekend": "Weekend session",
}


# Build each input control from metadata saved during training.
def make_input_component(column: str):
    label = DISPLAY_LABELS[column]
    if column in CATEGORICAL_FEATURES:
        choices = category_choices.get(column, [])
        if not choices:
            raise ValueError(f"No category options were saved for {column}.")
        return gr.Dropdown(
            choices=choices,
            value=feature_defaults[column],
            label=label,
        )
    if column in NUMERIC_INPUT_FEATURES:
        default = float(feature_defaults[column])
        bounds = feature_bounds[column]
        low, high = float(bounds[0]), float(bounds[1])
        if column in {"PageValues", "BounceRates", "ExitRates", "SpecialDay"} and high > low:
            return gr.Slider(
                minimum=low,
                maximum=high,
                value=min(max(default, low), high),
                label=label,
            )
        return gr.Number(value=default, label=label)
    raise ValueError(f"No input component configured for feature: {column}")


# Validate a session, score it, assign a segment, and return explainable visuals.
def predict_purchase(*args):
    try:
        if len(args) != len(features_list):
            raise ValueError(f"Expected {len(features_list)} inputs, received {len(args)}.")

        row = dict(zip(features_list, args))
        for column in NUMERIC_INPUT_FEATURES:
            value = row[column]
            if value is None or pd.isna(value):
                value = feature_defaults[column]
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"{column} must be a finite number.")
            if value < 0:
                raise ValueError(f"{column} cannot be negative.")
            row[column] = value

        for column in CATEGORICAL_FEATURES:
            if row[column] not in category_choices[column]:
                raise ValueError(f"Please select a valid value for {column}.")

        input_frame = pd.DataFrame([row], columns=features_list)
        engineered_frame = engineer_features(input_frame)

        probabilities = model.predict_proba(engineered_frame)[0]
        classes = list(model.classes_)
        if 0 not in classes or 1 not in classes:
            raise ValueError(f"Expected binary model classes 0 and 1, got {classes}.")

        purchase_probability = float(probabilities[classes.index(1)])
        no_purchase_probability = float(probabilities[classes.index(0)])
        prediction = int(purchase_probability >= purchase_threshold)
        segment_id = int(cluster_model.predict(make_cluster_features(input_frame))[0])
        segment_profile = segment_profiles.loc[segment_id]

        probability_fig, probability_ax = plt.subplots(figsize=(7, 2.5), facecolor="#f5f8f6")
        probability_ax.set_facecolor("#f5f8f6")
        probability_labels = ["No purchase", "Purchase"]
        probability_values = [no_purchase_probability, purchase_probability]
        probability_bars = probability_ax.barh(
            probability_labels,
            probability_values,
            color=["#b9c9c3", "#0f766e"],
            height=0.56,
        )
        probability_ax.set_xlim(0, 1)
        probability_ax.set_xlabel("Model-estimated probability")
        probability_ax.xaxis.grid(True, color="#dce6e2", linewidth=0.8)
        probability_ax.set_axisbelow(True)
        probability_ax.tick_params(axis="both", length=0, colors="#475569")
        for spine in probability_ax.spines.values():
            spine.set_visible(False)
        for bar, value in zip(probability_bars, probability_values):
            probability_ax.text(
                min(value + 0.015, 0.88),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1%}",
                va="center",
                color="#0f172a",
                fontsize=10,
            )
        probability_fig.tight_layout(pad=1.4)

        segment_fig, segment_ax = plt.subplots(figsize=(7, 3.0), facecolor="#f5f8f6")
        segment_ax.set_facecolor("#f5f8f6")
        ordered_segments = segment_profiles.sort_index()
        segment_ids = ordered_segments.index.astype(int).tolist()
        purchase_rates = ordered_segments["ObservedPurchaseRate"].astype(float).tolist()
        colors = ["#0f766e" if item == segment_id else "#b9c9c3" for item in segment_ids]
        bars = segment_ax.bar(
            [f"Segment {item}" for item in segment_ids],
            purchase_rates,
            color=colors,
            width=0.58,
        )
        segment_ax.set_ylabel("Observed purchase rate")
        segment_ax.set_ylim(0, max(max(purchase_rates) * 1.2, 0.05))
        segment_ax.yaxis.grid(True, color="#dce6e2", linewidth=0.8)
        segment_ax.set_axisbelow(True)
        segment_ax.tick_params(axis="both", length=0, colors="#475569")
        for spine in segment_ax.spines.values():
            spine.set_visible(False)
        for bar, rate in zip(bars, purchase_rates):
            segment_ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{rate:.1%}",
                ha="center",
                va="bottom",
                color="#0f172a",
                fontsize=10,
            )
        segment_fig.tight_layout(pad=1.4)

        outcome = "Purchase predicted" if prediction == 1 else "No purchase predicted"
        explanation = (
            f"### {outcome}\n\n"
            f"**Purchase probability:** {purchase_probability:.2%} "
            f"(decision threshold: {purchase_threshold:.2f})\n\n"
            f"**Assigned browsing segment:** {segment_id}\n\n"
            f"- Sessions in segment: {int(segment_profile['Sessions']):,}\n"
            f"- Median product pages: {segment_profile['MedianProductPages']:.1f}\n"
            f"- Median total pages: {segment_profile['MedianTotalPages']:.1f}\n"
            f"- Mean bounce rate: {segment_profile['MeanBounceRate']:.2%}\n"
            f"- Historical segment purchase rate: {segment_profile['ObservedPurchaseRate']:.2%}\n\n"
            "The segment rate describes past sessions assigned to this group; it is not this "
            "visitor's individual prediction and does not imply causation."
        )
        return probability_fig, segment_fig, explanation

    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return None, None, f"**Could not generate a prediction:** `{exc}`"


# Present an organized session form beside the prediction and segment results.
app_css = """
.gradio-container {
    max-width: 1440px !important;
    background: #e8efec;
    color-scheme: light;
}
#app-shell {
    max-width: 1440px;
    margin: 0 auto;
}
#app-hero .hero-card {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(280px, 0.65fr);
    align-items: center;
    gap: 28px;
    padding: 32px 36px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 24px;
    color: #f8fafc;
    background: linear-gradient(120deg, #0f172a 0%, #164e63 100%);
    box-shadow: 0 16px 38px rgba(15, 23, 42, 0.15);
}
#app-hero .eyebrow {
    margin: 0 0 10px;
    color: #99f6e4;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}
#app-hero h1 {
    margin: 0;
    color: #ffffff;
    font-size: clamp(2rem, 4vw, 3rem);
    line-height: 1.1;
}
#app-hero .hero-description {
    max-width: 660px;
    margin: 12px 0 0;
    color: #cbd5e1;
    font-size: 1rem;
    line-height: 1.65;
}
#app-hero .hero-stats {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
}
#app-hero .hero-stat {
    padding: 14px 16px;
    border: 1px solid rgba(255, 255, 255, 0.13);
    border-radius: 15px;
    background: rgba(255, 255, 255, 0.08);
}
#app-hero .hero-stat span {
    display: block;
    margin-bottom: 5px;
    color: #99f6e4;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
#app-hero .hero-stat strong {
    color: #ffffff;
    font-size: 1rem;
}
#input-panel, #results-panel {
    padding: 22px;
    border: 1px solid #d9e3df;
    border-radius: 20px;
    background: #f6f9f7;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
}
#input-panel .styler, #results-panel .styler {
    background: transparent !important;
}
#analyze-button button {
    min-height: 52px;
    border-radius: 14px;
    font-size: 1rem;
    font-weight: 700;
}
#app-note {
    color: #64748b;
    font-size: 0.9rem;
}
@media (max-width: 900px) {
    #app-hero .hero-card {
        grid-template-columns: 1fr;
        padding: 26px 22px;
    }
}
"""

model_pr_auc = float(bundle["model_metrics"]["pr_auc"])
segment_count = len(segment_profiles)
input_components: dict[str, Any] = {}
app_theme = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="cyan",
    neutral_hue="slate",
    radius_size="lg",
    spacing_size="md",
).set(
    body_background_fill="#e8efec",
    body_background_fill_dark="#e8efec",
    body_text_color="#0f172a",
    body_text_color_dark="#0f172a",
    background_fill_primary="#f6f9f7",
    background_fill_primary_dark="#f6f9f7",
    background_fill_secondary="#edf3f0",
    background_fill_secondary_dark="#edf3f0",
    border_color_primary="#d9e3df",
    border_color_primary_dark="#d9e3df",
    block_background_fill="#f6f9f7",
    block_background_fill_dark="#f6f9f7",
    block_border_color="#d9e3df",
    block_border_color_dark="#d9e3df",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="#334155",
    block_label_text_color_dark="#334155",
    block_title_background_fill="#edf3f0",
    block_title_background_fill_dark="#edf3f0",
    block_title_text_color="#0f172a",
    block_title_text_color_dark="#0f172a",
    accordion_text_color="#0f172a",
    accordion_text_color_dark="#0f172a",
    input_background_fill="#edf3f0",
    input_background_fill_dark="#edf3f0",
    input_border_color="#d2ded9",
    input_border_color_dark="#d2ded9",
    input_placeholder_color="#64748b",
    input_placeholder_color_dark="#64748b",
)
with gr.Blocks(
    title="Shopper Intelligence",
    elem_id="app-shell",
) as interface:
    gr.HTML(
        f"""
        <div class="hero-card">
          <div>
            <p class="eyebrow">E-commerce session analytics</p>
            <h1>Shopper Intelligence</h1>
            <p class="hero-description">
              Understand purchase intent and browsing behavior from a session profile.
              Explore the likelihood estimate alongside the visitor's historical segment.
            </p>
          </div>
          <div class="hero-stats">
            <div class="hero-stat"><span>Prediction model</span><strong>{bundle['model_name']}</strong></div>
            <div class="hero-stat"><span>Holdout PR-AUC</span><strong>{model_pr_auc:.3f}</strong></div>
            <div class="hero-stat"><span>Decision threshold</span><strong>{purchase_threshold:.2f}</strong></div>
            <div class="hero-stat"><span>Browsing segments</span><strong>{segment_count}</strong></div>
          </div>
        </div>
        """,
        elem_id="app-hero",
    )

    with gr.Group(elem_id="input-panel"):
        gr.Markdown("## Build a session profile")
        gr.Markdown(
            "Enter the visitor and session signals below. Defaults are typical dataset values."
        )

        activity_features = [
            "Administrative",
            "Administrative_Duration",
            "Informational",
            "Informational_Duration",
            "ProductRelated",
            "ProductRelated_Duration",
        ]
        with gr.Accordion("Browsing activity", open=True):
            for start in range(0, len(activity_features), 2):
                with gr.Row():
                    for column in activity_features[start : start + 2]:
                        input_components[column] = make_input_component(column)

        engagement_features = [
            "BounceRates",
            "ExitRates",
            "PageValues",
            "SpecialDay",
        ]
        with gr.Accordion("Engagement signals", open=True):
            gr.Markdown(
                "Page value can depend on later browsing activity. Use it only when it "
                "would be available at the time you need a prediction."
            )
            for start in range(0, len(engagement_features), 2):
                with gr.Row():
                    for column in engagement_features[start : start + 2]:
                        input_components[column] = make_input_component(column)

        visitor_features = [
            "Month",
            "OperatingSystems",
            "Browser",
            "Region",
            "TrafficType",
            "VisitorType",
            "Weekend",
        ]
        with gr.Accordion("Visitor context", open=True):
            for start in range(0, len(visitor_features), 2):
                with gr.Row():
                    for column in visitor_features[start : start + 2]:
                        input_components[column] = make_input_component(column)

        analyze_button = gr.Button(
            "Analyze session",
            variant="primary",
            elem_id="analyze-button",
        )

    with gr.Group(elem_id="results-panel"):
        gr.Markdown("## Session insights")
        gr.Markdown(
            "Run an analysis to see the individual prediction and the segment's historical pattern."
        )
        explanation_output = gr.Markdown(
            "### Ready when you are\n\n"
            "Complete the session profile and select **Analyze session**."
        )
        with gr.Row(equal_height=False):
            with gr.Column():
                gr.Markdown("### Individual purchase likelihood")
                probability_output = gr.Plot(show_label=False)
            with gr.Column():
                gr.Markdown("### Historical segment comparison")
                segment_output = gr.Plot(show_label=False)
        gr.Markdown(
            "Segment purchase rates summarize past sessions; they are not individual predictions "
            "or evidence of causation.",
            elem_id="app-note",
        )

    ordered_inputs = [input_components[column] for column in features_list]
    analyze_button.click(
        fn=predict_purchase,
        inputs=ordered_inputs,
        outputs=[probability_output, segment_output, explanation_output],
        show_progress="minimal",
        scroll_to_output=True,
    )


# Railway supplies PORT; local execution uses Gradio's automatically selected port.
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
        theme=app_theme,
        css=app_css,
        ssr_mode=False,
        root_path=os.environ.get("GRADIO_ROOT_PATH", ""),
        strict_cors=False,
    )
