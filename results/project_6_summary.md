# Project 6: E-Commerce Purchase Prediction & Behavior Mining

## Dataset and preparation

Source: UCI Online Shoppers Purchasing Intention Dataset ([dataset page](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), [DOI 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q)); licensed under CC BY 4.0.
- Each row represents a browser session. The source has 12,330 sessions and 17 input attributes; 12,205 sessions remain after cleaning.
- The Revenue target is binary; the positive purchase class represents 15.6% of cleaned sessions.

| attribute | role | data_type | description |
| --- | --- | --- | --- |
| Administrative | input | numeric | Administrative pages viewed |
| Administrative_Duration | input | numeric | Time on administrative pages, seconds |
| Informational | input | numeric | Informational pages viewed |
| Informational_Duration | input | numeric | Time on informational pages, seconds |
| ProductRelated | input | numeric | Product-related pages viewed |
| ProductRelated_Duration | input | numeric | Time on product-related pages, seconds |
| BounceRates | input | numeric | Session bounce-rate measure |
| ExitRates | input | numeric | Session exit-rate measure |
| PageValues | input | numeric | Analytics page-value measure |
| SpecialDay | input | numeric | Proximity to a special shopping day |
| Month | input | categorical | Month of the session |
| OperatingSystems | input | categorical | Operating-system category code |
| Browser | input | categorical | Browser category code |
| Region | input | categorical | Region category code |
| TrafficType | input | categorical | Traffic-source category code |
| VisitorType | input | categorical | New, returning, or other visitor |
| Weekend | input | boolean | Whether the session was on a weekend |
| Revenue | target | boolean | Target: whether the session ended with a purchase |

- Missing values in the source: 0.
- Repeated input rows removed before splitting: 125.
- Repeated input rows had no conflicting Revenue labels; exact feature duplicates were removed before splitting to prevent identical inputs crossing partitions.
- IQR outliers were counted and inspected, not deleted: large page counts and durations are plausible session behavior. Numeric features are imputed/scaled inside each training fold; categorical attributes are mode-imputed and one-hot encoded inside each fold.
- Engineered total pages, total browsing duration, average duration per page, and page-share features.
- Class weights are used for the supervised classifiers; synthetic oversampling is avoided so generated examples cannot cross validation boundaries.
- A stratified 80/20 split is used; preprocessing and selection are fitted only on training data.

## Exploratory analysis

- **Outcome balance:** Purchases account for 15.6% of cleaned sessions; the target is imbalanced, so accuracy alone is not an adequate model metric.
- **Product browsing:** Median product-related pages are 16 for non-purchase sessions and 29 for purchase sessions.
- **Browsing duration:** Median product-page time is 526 seconds for non-purchase sessions and 1110 seconds for purchase sessions.
- **Bounce and exit rates:** Bounce and exit rates have a Pearson correlation of 0.90; their close relationship means they may carry overlapping information.
- **Page value:** Median PageValues are 0 for non-purchase sessions and 16.8 for purchase sessions. PageValues is a potential timing/leakage risk and is tested separately in model evaluation.
- **Product-page counts:** The distributions show the spread of product-page browsing for each outcome; the difference in medians is shown in the product-browsing chart interpretation above.
- **Monthly conversion:** Observed purchase rates range from 1.7% in Feb to 25.5% in Nov; this is descriptive and may reflect seasonality or sample composition.
- **Visitor type:** Observed purchase rates by visitor type are New_Visitor: 24.9% (n=1,693); Other: 19.8% (n=81); Returning_Visitor: 14.1% (n=10,431). These group rates are not causal effects.
- **Weekend behavior:** Observed purchase rates are weekday: 15.1% (n=9,346); weekend: 17.5% (n=2,859).
- **Correlation heatmap:** The largest absolute linear correlations with Revenue are PageValues (+0.49), ExitRates (-0.20), ProductRelated (+0.16). Correlation does not establish causation, and nonlinear relationships may not appear strongly here.

## Model comparison and evaluation

Training-only cross-validation selected **Tuned random forest** by average precision.
Best random-forest search parameters: `{'classifier__n_estimators': 120, 'classifier__min_samples_leaf': 7, 'classifier__max_features': 'sqrt', 'classifier__max_depth': None, 'classifier__class_weight': None}`.

Holdout results at a 0.5 threshold:

| model | threshold | accuracy | precision | recall | f1 | roc_auc | pr_auc | specificity | false_positive_rate | true_negatives | false_positives | false_negatives | true_positives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tuned random forest | 0.500 | 0.901 | 0.789 | 0.500 | 0.612 | 0.925 | 0.731 | 0.975 | 0.025 | 2008 | 51 | 191 | 191 |
| Random forest | 0.500 | 0.902 | 0.701 | 0.649 | 0.674 | 0.926 | 0.725 | 0.949 | 0.051 | 1953 | 106 | 134 | 248 |
| Logistic regression | 0.500 | 0.846 | 0.504 | 0.806 | 0.620 | 0.911 | 0.664 | 0.853 | 0.147 | 1756 | 303 | 74 | 308 |
| Logistic regression with feature selection | 0.500 | 0.844 | 0.501 | 0.798 | 0.616 | 0.911 | 0.662 | 0.852 | 0.148 | 1755 | 304 | 77 | 305 |
| Decision tree | 0.500 | 0.835 | 0.483 | 0.788 | 0.599 | 0.870 | 0.615 | 0.844 | 0.156 | 1737 | 322 | 81 | 301 |
| Random forest without PageValues | 0.500 | 0.836 | 0.446 | 0.196 | 0.273 | 0.781 | 0.360 | 0.955 | 0.045 | 1966 | 93 | 307 | 75 |
| Logistic regression without PageValues | 0.500 | 0.649 | 0.278 | 0.780 | 0.410 | 0.756 | 0.332 | 0.624 | 0.376 | 1285 | 774 | 84 | 298 |
| Dummy baseline | 0.500 | 0.844 | 0.000 | 0.000 | 0.000 | 0.500 | 0.156 | 1.000 | 0.000 | 2059 | 0 | 382 | 0 |

Selected model threshold from out-of-fold training predictions: 0.324.

Selected-threshold holdout metrics:

| threshold | accuracy | precision | recall | f1 | roc_auc | pr_auc | specificity | false_positive_rate | true_negatives | false_positives | false_negatives | true_positives | model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.324 | 0.897 | 0.650 | 0.736 | 0.690 | 0.925 | 0.731 | 0.927 | 0.073 | 1908 | 151 | 101 | 281 | Tuned random forest |

Confusion matrix at the selected threshold (rows=true class [no purchase, purchase], columns=predicted class [no purchase, purchase]):

`[[1908, 151], [101, 281]]`

Top held-out permutation importance features:

| feature | importance_mean | importance_std |
| --- | --- | --- |
| PageValues | 0.5187 | 0.0188 |
| Month | 0.0425 | 0.0032 |
| ExitRates | 0.0374 | 0.0252 |
| VisitorType | 0.0150 | 0.0075 |
| ProductRelated_Duration | 0.0120 | 0.0031 |

The feature-selection logistic regression is compared against the full-feature logistic regression in the CV and holdout comparison tables.

PageValues timing-risk ablation on the holdout set:

| model | pr_auc | roc_auc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| Random forest | 0.725 | 0.926 | 0.701 | 0.649 | 0.674 |
| Random forest without PageValues | 0.360 | 0.781 | 0.446 | 0.196 | 0.273 |

PageValues may not be available until late in a session. The ablation quantifies its predictive contribution; deploy only features available at the intended decision time.

## Session segments

Selected 2 clusters using the highest silhouette score among k=2..6 on a reproducible sample. Profiles include browsing behavior and observed purchase rate; revenue is not used to fit the clusters.

| clusters | inertia | silhouette |
| --- | --- | --- |
| 2 | 20690.730 | 0.468 |
| 3 | 14440.084 | 0.319 |
| 4 | 11238.072 | 0.309 |
| 5 | 9500.804 | 0.293 |
| 6 | 8342.627 | 0.306 |

| Segment | Sessions | ObservedPurchaseRate | MedianProductPages | MedianTotalPages | MedianPageValues | MeanBounceRate | MeanExitRate | MedianBrowsingDuration | SessionShare |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 3050 | 0.032 | 4.000 | 4.000 | 0.000 | 0.059 | 0.095 | 78.175 | 0.250 |
| 1 | 9155 | 0.198 | 26.000 | 29.000 | 0.000 | 0.007 | 0.024 | 1053.952 | 0.750 |

## Evidence-based findings

1. The cleaned dataset contains 12,205 sessions and 15.6% purchases. Use precision-recall metrics and stratified evaluation rather than accuracy alone when comparing classifiers.
2. Observed monthly purchase rates range from 1.7% (Feb) to 25.5% (Nov); campaign planning can account for this difference, but the observational pattern does not prove a seasonal cause.
3. Visitor-type purchase rates: New_Visitor 24.9%, Other 19.8%, Returning_Visitor 14.1%. Use these as descriptive group comparisons, not as causal effects.
4. Median PageValues are 0 for non-purchase sessions and 16.8 for purchase sessions. Because this metric may depend on pages visited late in a session, use the with/without ablation and verify its availability at scoring time before deployment.
5. On the holdout set, the fixed random-forest PR-AUC is 0.725 with PageValues and 0.360 without it. Choose the production feature set based on when a prediction is intended to be made, not only on the higher score.
6. Training-only cross-validation selected Tuned random forest; its holdout PR-AUC is 0.731 and its holdout ROC-AUC is 0.925. At the threshold selected from training out-of-fold predictions, purchase recall is 73.6%.
7. Top permutation-importance features are PageValues, Month, ExitRates. Prioritize these for UX hypotheses, then validate any changes with a controlled experiment.
8. Cluster 1 has the highest observed segment purchase rate (19.8%) among 2 segments. Compare its browsing profile with other groups when tailoring analysis; segment membership is not a purchase guarantee.
9. Identical feature rows occurred 125 times beyond their first occurrence and had no conflicting labels. They were deduplicated before the train/test split to avoid identical examples appearing in both partitions.

## Limitations and prioritized future work

1. **Potential late-session information in PageValues (high impact, feasible).** The holdout ablation is included above, but the dataset does not establish exactly when the field becomes available operationally. Confirm scoring-time availability, then train on features available at that point and compare PR-AUC, purchase recall, and calibration.
2. **Historical and limited session-level data (high impact, medium feasibility).** The 2018 dataset is not a live population and lacks longitudinal user identifiers. Evaluate on newer sessions with a chronological and user-grouped split; report PR-AUC, calibration, and performance by month and visitor type.
3. **No production monitoring or online feedback (medium impact, feasible).** Add privacy-conscious monitoring for input distributions, prediction rates, latency, and delayed labels. Test alerts with simulated drift and compare monthly PR-AUC/calibration against the deployment baseline.
4. **Manual single-session interaction only (medium impact, medium feasibility).** Add validated CSV batch scoring and aggregate segment summaries; test with known rows, invalid files, and throughput/latency targets.
5. **Threshold is tuned for F1, not business costs (high impact, medium feasibility).** Choose a threshold using explicit false-positive and missed-purchase costs, then validate the resulting precision/recall trade-off with stakeholders and a prospective test.

## Reproducibility

Random seed: 42. Python scikit-learn version: 1.8.0.
Run `python project_workflow.py` or execute `Project_6_Analysis.ipynb` from the project root.
This analysis is observational; segment and feature relationships do not establish causality.
