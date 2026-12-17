# ============================================================
# 23. FINAL REPRODUCIBILITY AND EVALUATION BLOCK
#
# Supervisor Comments 16 and 17
#
# IMPORTANT:
#   - NO model is fitted in this block.
#   - NO threshold is selected in this block.
#   - NO probability is simulated.
#
# Everything below uses the SAME fixed 2025 predictions:
#
#   y_test
#   p_LR
#   p_RF
#   p_XGB
#   p_ANN
#   p_Stacked
#
# Thresholds were selected from the 2024 validation cohort only.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests


RANDOM_STATE = 42
N_BOOTSTRAP = 5000


# ============================================================
# 23.1 FREEZE ACTUAL 2025 TEST DATA AND PREDICTIONS
# ============================================================

y_test_final = np.asarray(y_test).astype(int)

FINAL_TEST_PROBS = {
    "LR": np.asarray(test_probabilities["LR"]),
    "RF": np.asarray(test_probabilities["RF"]),
    "XGB": np.asarray(test_probabilities["XGB"]),
    "ANN": np.asarray(test_probabilities["ANN"]),
    "Stacked": np.asarray(test_probabilities["Stacked"])
}


# ------------------------------------------------------------
# Integrity checks
# ------------------------------------------------------------

n_test = len(y_test_final)

assert set(np.unique(y_test_final)).issubset({0, 1})

for model_name, probs in FINAL_TEST_PROBS.items():

    assert len(probs) == n_test, (
        f"{model_name}: prediction length does not match y_test."
    )

    assert np.isfinite(probs).all(), (
        f"{model_name}: predictions contain NaN/Inf."
    )

    assert ((probs >= 0) & (probs <= 1)).all(), (
        f"{model_name}: probabilities outside [0,1]."
    )


# ------------------------------------------------------------
# Create the authoritative 2025 prediction dataset
# ------------------------------------------------------------

final_predictions_2025 = pd.DataFrame({

    "y_test": y_test_final,

    "p_LR":
        FINAL_TEST_PROBS["LR"],

    "p_RF":
        FINAL_TEST_PROBS["RF"],

    "p_XGB":
        FINAL_TEST_PROBS["XGB"],

    "p_ANN":
        FINAL_TEST_PROBS["ANN"],

    "p_Stacked":
        FINAL_TEST_PROBS["Stacked"]
})


final_predictions_2025.to_csv(
    "FINAL_2025_TEST_PREDICTIONS.csv",
    index=False
)


print("\n" + "=" * 80)
print("FINAL 2025 TEST PREDICTIONS")
print("=" * 80)

print("Number of test observations:", len(final_predictions_2025))
print("Number of claimants:", y_test_final.sum())
print("Number of non-claimants:", len(y_test_final) - y_test_final.sum())
print("Observed prevalence:", round(y_test_final.mean(), 6))

print("\nFirst five observations:")
print(final_predictions_2025.head())


# ============================================================
# 23.2 REPRODUCE ALL PERFORMANCE METRICS
# ============================================================

metric_rows = []


for model_name, probs in FINAL_TEST_PROBS.items():

    # Threshold fixed from 2024 validation cohort
    threshold = VALIDATION_THRESHOLDS[model_name]

    y_pred = (probs >= threshold).astype(int)

    metric_rows.append({

        "Model": model_name,

        "Average Precision":
            average_precision_score(
                y_test_final,
                probs
            ),

        "ROC-AUC":
            roc_auc_score(
                y_test_final,
                probs
            ),

        "Brier Score":
            brier_score_loss(
                y_test_final,
                probs
            ),

        "Log Loss":
            log_loss(
                y_test_final,
                probs,
                labels=[0, 1]
            ),

        "Threshold":
            threshold,

        "Precision":
            precision_score(
                y_test_final,
                y_pred,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_test_final,
                y_pred,
                zero_division=0
            ),

        "F1-score":
            f1_score(
                y_test_final,
                y_pred,
                zero_division=0
            )
    })


FINAL_METRICS = (
    pd.DataFrame(metric_rows)
    .set_index("Model")
)


print("\n" + "=" * 80)
print("FINAL 2025 OUT-OF-TIME PERFORMANCE")
print("=" * 80)

print(
    FINAL_METRICS.round(4)
)


FINAL_METRICS.to_csv(
    "FINAL_2025_MODEL_METRICS.csv"
)


# ============================================================
# 23.3 ROC CURVES
# ============================================================

plt.figure(figsize=(9, 7))


for model_name, probs in FINAL_TEST_PROBS.items():

    fpr, tpr, thresholds = roc_curve(
        y_test_final,
        probs
    )

    auc = roc_auc_score(
        y_test_final,
        probs
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {auc:.4f})"
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Chance (AUC = 0.5000)"
)

plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")

plt.title(
    "Receiver Operating Characteristic Curves\n"
    "2025 Out-of-Time Test Cohort"
)

plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "FINAL_ROC_CURVES_2025.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 23.4 PRECISION-RECALL CURVES
# ============================================================

plt.figure(figsize=(9, 7))


prevalence = y_test_final.mean()


for model_name, probs in FINAL_TEST_PROBS.items():

    precision, recall, thresholds = (
        precision_recall_curve(
            y_test_final,
            probs
        )
    )

    ap = average_precision_score(
        y_test_final,
        probs
    )

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{model_name} (AP = {ap:.4f})"
    )


plt.axhline(
    y=prevalence,
    linestyle="--",
    linewidth=1.5,
    label=f"No-skill baseline = {prevalence:.3f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title(
    "Precision-Recall Curves\n"
    "2025 Out-of-Time Test Cohort"
)

plt.legend(loc="lower left")
plt.tight_layout()

plt.savefig(
    "FINAL_PR_CURVES_2025.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 23.5 CALIBRATION CURVES
# ============================================================

plt.figure(figsize=(9, 7))


for model_name, probs in FINAL_TEST_PROBS.items():

    fraction_positive, mean_predicted = (
        calibration_curve(
            y_test_final,
            probs,
            n_bins=10,
            strategy="quantile"
        )
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        linewidth=2,
        label=model_name
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Perfect calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Fraction of Claimants")

plt.title(
    "Calibration Curves\n"
    "2025 Out-of-Time Test Cohort"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    "FINAL_CALIBRATION_CURVES_2025.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 23.6 CALIBRATION INTERCEPT AND SLOPE
# ============================================================

def calibration_intercept_slope(
    y_true,
    y_prob,
    epsilon=1e-6
):

    p = np.clip(
        np.asarray(y_prob),
        epsilon,
        1 - epsilon
    )

    logit_p = np.log(
        p / (1 - p)
    ).reshape(-1, 1)

    # Unpenalized logistic recalibration model
    calibration_model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000
    )

    calibration_model.fit(
        logit_p,
        y_true
    )

    intercept = float(
        calibration_model.intercept_[0]
    )

    slope = float(
        calibration_model.coef_[0, 0]
    )

    return intercept, slope


calibration_rows = []


for model_name, probs in FINAL_TEST_PROBS.items():

    intercept, slope = (
        calibration_intercept_slope(
            y_test_final,
            probs
        )
    )

    calibration_rows.append({

        "Model": model_name,

        "Brier Score":
            brier_score_loss(
                y_test_final,
                probs
            ),

        "Calibration Intercept":
            intercept,

        "Calibration Slope":
            slope
    })


CALIBRATION_RESULTS = (
    pd.DataFrame(calibration_rows)
    .set_index("Model")
)


print("\n" + "=" * 80)
print("CALIBRATION ANALYSIS")
print("=" * 80)

print(
    CALIBRATION_RESULTS.round(4)
)


CALIBRATION_RESULTS.to_csv(
    "FINAL_2025_CALIBRATION_RESULTS.csv"
)


# ============================================================
# 23.7 STRATIFIED PAIRED BOOTSTRAP
# ============================================================
#
# Resample claimants and non-claimants separately.
#
# IMPORTANT:
# The same bootstrap indices are used for ALL models in each
# replication. This preserves the paired comparison.
# ============================================================

rng = np.random.default_rng(
    RANDOM_STATE
)


positive_index = np.where(
    y_test_final == 1
)[0]

negative_index = np.where(
    y_test_final == 0
)[0]


MODEL_NAMES = list(
    FINAL_TEST_PROBS.keys()
)


# Storage for bootstrap metrics
bootstrap_metrics = {

    model_name: {
        "AP": [],
        "ROC-AUC": [],
        "Brier Score": [],
        "Log Loss": [],
        "Precision": [],
        "Recall": [],
        "F1-score": []
    }

    for model_name in MODEL_NAMES
}


# Storage for paired Stack - Standalone comparisons
standalone_models = [
    "LR",
    "RF",
    "XGB",
    "ANN"
]


paired_differences = {

    model_name: {
        "AP": [],
        "ROC-AUC": [],
        "Brier Score": [],
        "Log Loss": []
    }

    for model_name in standalone_models
}


print(
    f"\nRunning {N_BOOTSTRAP:,}-replication "
    "paired stratified bootstrap..."
)


for b in range(N_BOOTSTRAP):

    sampled_positive = rng.choice(
        positive_index,
        size=len(positive_index),
        replace=True
    )

    sampled_negative = rng.choice(
        negative_index,
        size=len(negative_index),
        replace=True
    )

    bootstrap_index = np.concatenate([
        sampled_positive,
        sampled_negative
    ])

    # Optional shuffle; does not change the metrics
    rng.shuffle(bootstrap_index)

    y_b = y_test_final[
        bootstrap_index
    ]


    # --------------------------------------------------------
    # Calculate every model's metrics using SAME bootstrap sample
    # --------------------------------------------------------

    current_metrics = {}


    for model_name in MODEL_NAMES:

        p_b = FINAL_TEST_PROBS[
            model_name
        ][bootstrap_index]

        threshold = (
            VALIDATION_THRESHOLDS[
                model_name
            ]
        )

        y_pred_b = (
            p_b >= threshold
        ).astype(int)


        current_metrics[model_name] = {

            "AP":
                average_precision_score(
                    y_b,
                    p_b
                ),

            "ROC-AUC":
                roc_auc_score(
                    y_b,
                    p_b
                ),

            "Brier Score":
                brier_score_loss(
                    y_b,
                    p_b
                ),

            "Log Loss":
                log_loss(
                    y_b,
                    p_b,
                    labels=[0, 1]
                ),

            "Precision":
                precision_score(
                    y_b,
                    y_pred_b,
                    zero_division=0
                ),

            "Recall":
                recall_score(
                    y_b,
                    y_pred_b,
                    zero_division=0
                ),

            "F1-score":
                f1_score(
                    y_b,
                    y_pred_b,
                    zero_division=0
                )
        }


        for metric_name, value in (
            current_metrics[
                model_name
            ].items()
        ):

            bootstrap_metrics[
                model_name
            ][metric_name].append(
                value
            )


    # --------------------------------------------------------
    # Paired differences:
    #
    # Stack - standalone
    #
    # For AP and ROC-AUC:
    #     positive difference favours Stack
    #
    # For Brier / Log Loss:
    #     negative difference favours Stack
    # --------------------------------------------------------

    for comparator in standalone_models:

        for metric_name in [
            "AP",
            "ROC-AUC",
            "Brier Score",
            "Log Loss"
        ]:

            difference = (
                current_metrics["Stacked"][
                    metric_name
                ]
                -
                current_metrics[comparator][
                    metric_name
                ]
            )

            paired_differences[
                comparator
            ][metric_name].append(
                difference
            )

# ============================================================
# Metric-name mapping between bootstrap labels and
# FINAL_METRICS column names
# ============================================================

METRIC_COLUMN_MAP = {
    "AP": "Average Precision",
    "ROC-AUC": "ROC-AUC",
    "Brier Score": "Brier Score",
    "Log Loss": "Log Loss",
    "Precision": "Precision",
    "Recall": "Recall",
    "F1-score": "F1-score"
}



# ============================================================
# 23.8 BOOTSTRAP CIs FOR EACH MODEL
# ============================================================

# ============================================================
# 23.8 BOOTSTRAP CIs FOR EACH MODEL
# ============================================================

bootstrap_ci_rows = []

for model_name in MODEL_NAMES:

    for metric_name, values in bootstrap_metrics[model_name].items():

        values = np.asarray(values)

        # Map bootstrap metric name to FINAL_METRICS column
        final_column = METRIC_COLUMN_MAP[metric_name]

        point_estimate = FINAL_METRICS.loc[
            model_name,
            final_column
        ]

        lower = np.quantile(values, 0.025)
        upper = np.quantile(values, 0.975)

        bootstrap_ci_rows.append({

            "Model": model_name,
            "Metric": metric_name,
            "Point Estimate": point_estimate,
            "CI Lower": lower,
            "CI Upper": upper
        })


BOOTSTRAP_CI = pd.DataFrame(
    bootstrap_ci_rows
)


print("\n" + "=" * 80)
print("95% BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 80)

print(
    BOOTSTRAP_CI
    .round(4)
    .to_string(index=False)
)


BOOTSTRAP_CI.to_csv(
    "FINAL_2025_BOOTSTRAP_CI.csv",
    index=False
)


# ============================================================
# 23.9 PAIRED STACK VS STANDALONE COMPARISONS
#      WITH NULL-CENTRED BOOTSTRAP P-VALUES
# ============================================================

paired_rows = []

for comparator in standalone_models:

    for metric_name, values in paired_differences[comparator].items():

        values = np.asarray(values, dtype=float)

        # Translate bootstrap metric label to metrics-table column
        final_column = METRIC_COLUMN_MAP[metric_name]

        stack_value = FINAL_METRICS.loc[
            "Stacked",
            final_column
        ]

        comparator_value = FINAL_METRICS.loc[
            comparator,
            final_column
        ]

        # Observed difference: Stacked - Standalone
        observed_difference = (
            stack_value
            -
            comparator_value
        )

        # ----------------------------------------------------
        # 95% paired bootstrap percentile confidence interval
        # ----------------------------------------------------

        lower = np.quantile(
            values,
            0.025
        )

        upper = np.quantile(
            values,
            0.975
        )

        # ----------------------------------------------------
        # Two-sided null-centred paired bootstrap p-value
        #
        # H0: Population performance difference = 0
        # H1: Population performance difference != 0
        #
        # Centre the bootstrap differences around the
        # observed difference to approximate the null
        # distribution of the test statistic.
        # ----------------------------------------------------

        bootstrap_null_statistics = (
            values - observed_difference
        )

        extreme_count = np.count_nonzero(
            np.abs(bootstrap_null_statistics)
            >= np.abs(observed_difference)
        )

        # Add-one correction avoids reporting p = 0
        raw_p = (
            extreme_count + 1
        ) / (
            len(values) + 1
        )

        # ----------------------------------------------------
        # Store comparison results
        # ----------------------------------------------------

        paired_rows.append({

            "Metric": metric_name,

            "Comparison":
                f"Stacked vs {comparator}",

            "Observed Difference":
                observed_difference,

            "CI Lower":
                lower,

            "CI Upper":
                upper,

            "Raw p-value":
                raw_p
        })


# ============================================================
# CREATE FINAL PAIRED BOOTSTRAP RESULTS TABLE
# ============================================================

PAIRED_BOOTSTRAP = pd.DataFrame(
    paired_rows
)

# ============================================================
# 23.10 HOLM CORRECTION FOR PRIMARY AP COMPARISONS
# ============================================================

PAIRED_BOOTSTRAP[
    "Holm-adjusted p-value"
] = np.nan


ap_mask = (
    PAIRED_BOOTSTRAP["Metric"]
    == "AP"
)


ap_raw_p = (
    PAIRED_BOOTSTRAP
    .loc[
        ap_mask,
        "Raw p-value"
    ]
    .to_numpy()
)


reject, adjusted_p, _, _ = multipletests(
    ap_raw_p,
    alpha=0.05,
    method="holm"
)


PAIRED_BOOTSTRAP.loc[
    ap_mask,
    "Holm-adjusted p-value"
] = adjusted_p


print("\n" + "=" * 80)
print(
    "PAIRED STRATIFIED BOOTSTRAP: "
    "STACKED VS STANDALONE MODELS"
)
print("=" * 80)

print(
    PAIRED_BOOTSTRAP.round(5)
    .to_string(index=False)
)


PAIRED_BOOTSTRAP.to_csv(
    "FINAL_2025_PAIRED_BOOTSTRAP.csv",
    index=False
)

print("\n" + "=" * 80)
print(
    "PAIRED STRATIFIED BOOTSTRAP: "
    "STACKED VS STANDALONE MODELS"
)
print("=" * 80)

print(
    PAIRED_BOOTSTRAP
    .round(5)
    .to_string(index=False)
)

PAIRED_BOOTSTRAP.to_csv(
    "FINAL_2025_PAIRED_BOOTSTRAP.csv",
    index=False
)

# ============================================================
# 23.11 AP BOOTSTRAP FOREST PLOT
# ============================================================

ap_results = (
    PAIRED_BOOTSTRAP[
        PAIRED_BOOTSTRAP["Metric"]
        == "AP"
    ]
    .copy()
    .reset_index(drop=True)
)


positions = np.arange(
    len(ap_results)
)


means = (
    ap_results[
        "Observed Difference"
    ].to_numpy()
)

lower = (
    ap_results[
        "CI Lower"
    ].to_numpy()
)

upper = (
    ap_results[
        "CI Upper"
    ].to_numpy()
)


errors = np.vstack([

    means - lower,

    upper - means
])


plt.figure(
    figsize=(9, 6)
)


plt.errorbar(
    means,
    positions,
    xerr=errors,
    fmt="o",
    capsize=5
)


plt.axvline(
    x=0,
    linestyle="--"
)


plt.yticks(
    positions,
    ap_results["Comparison"]
)


plt.xlabel(
    r"$\Delta AP = AP_{Stacked} - AP_{Standalone}$"
)


plt.title(
    "Paired Stratified Bootstrap Comparison "
    "of Average Precision\n"
    "2025 Out-of-Time Test Cohort"
)


plt.tight_layout()


plt.savefig(
    "FINAL_AP_BOOTSTRAP_FOREST_2025.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# 23.12 FINAL FILE MANIFEST
# ============================================================

print("\n" + "=" * 80)
print("FINAL REPRODUCIBILITY FILES CREATED")
print("=" * 80)

print("""
1. FINAL_2025_TEST_PREDICTIONS.csv
2. FINAL_2025_MODEL_METRICS.csv
3. FINAL_2025_CALIBRATION_RESULTS.csv
4. FINAL_2025_BOOTSTRAP_CI.csv
5. FINAL_2025_PAIRED_BOOTSTRAP.csv
6. FINAL_ROC_CURVES_2025.png
7. FINAL_PR_CURVES_2025.png
8. FINAL_CALIBRATION_CURVES_2025.png
9. FINAL_AP_BOOTSTRAP_FOREST_2025.png
""")