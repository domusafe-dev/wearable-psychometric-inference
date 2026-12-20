# Computes, from the per-user predictions saved by 3_Test_models.py, how well each model recognizes users whose
# score deviates from the population mean (which constant baselines such as mean/median cannot do by construction):
#   - Spearman correlation between predicted and true scores (one-sided p-value, H1: rho > 0)
#   - AUC_high: users with true score >= mean + 1 SD vs the others, ranked by the predicted score
#   - AUC_low:  users with true score <= mean - 1 SD vs the others, ranked by minus the predicted score
#   - AUC_dev:  users beyond +-1 SD vs the others, ranked by |prediction - training mean|
# AUC p-values: one-sided Mann-Whitney U test.
# Calibration (TRIPOD convention, regression of the true score on the predicted score):
#   - bias: mean(predicted - true); > 0 means that the model overestimates on average
#   - calib_slope (with 95% CI) and calib_intercept of true ~ a + b * predicted:
#     b = 1 well calibrated, b > 1 predictions compressed towards the mean, b < 1 predictions too extreme,
#     b <= 0 no useful ranking. Undefined (NaN) for constant predictions.
#   - sd_ratio: SD(predicted) / SD(true); < 1 means that the predictions are less spread than the true scores
# Additional metrics:
#   - MAE_dev_<k>sd / MAE_nondev_<k>sd: MAE on the users whose true score is at least k SD away from the sample mean
#     (users of clinical interest) and on the remaining ones, for k in DEVIATION_LEVELS
#   - concordance_1sd: fraction of user pairs with true scores at least 1 SD apart that are ordered correctly (0.5 = chance)
#   - AUC_cutoff: users above a clinical cut-off vs the others (see CLINICAL_CUTOFFS)
# If the predictions do not contain the mean/median baselines, they are computed from the true scores (leave-one-
# subject-out: mean/median of the other users) and reported as BaselineMean/BaselineMedian.
# Results saved as deviation_metrics.csv in each results folder, together with calibration plots
# (calibration_<model>.png: true vs predicted score per questionnaire, one point per user)

import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, linregress, t as t_dist
import matplotlib
matplotlib.use("Agg")       # no window: the plots are only saved to file
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

DATASET_NAME = "train_set_v6_clean"
DEVIATION_LEVELS = [0.5, 1, 1.5]     # MAE on the users at least k SD away from the sample mean, for each k
# Clinical cut-offs: (cut-off, strict inequality)
#   PSQI > 5: poor sleep quality (Buysse et al., 1989); STAI >= 40: clinically relevant anxiety (commonly used cut-off)
CLINICAL_CUTOFFS = {"Pittsburgh": (5, True), "STAI1": (40, False), "STAI2": (40, False)}
BASELINES = {"BaselineMean", "BaselineMedian", "Baseline_mean", "Baseline_median"}


def auc_and_p(labels, scores):
    if labels.sum() == 0 or labels.all():
        return np.nan, np.nan
    auc = roc_auc_score(labels, scores)
    try:
        p = mannwhitneyu(scores[labels], scores[~labels], alternative="greater").pvalue
    except ValueError:      # all scores identical (e.g. constant baseline): no ranking possible
        p = 1.0
    return auc, p


def calibration(y, p):
    # Regression of the true score on the predicted score; slope with its 95% confidence interval
    if np.ptp(p) == 0:
        return np.nan, np.nan, np.nan, np.nan
    fit = linregress(p, y)
    half_width = t_dist.ppf(0.975, len(y) - 2) * fit.stderr
    return fit.slope, fit.slope - half_width, fit.slope + half_width, fit.intercept


def calibration_plots(folder, data):
    # One figure per model, one panel per questionnaire: true score vs predicted score, with the line y = x
    # (perfect calibration) and the fitted calibration line
    for model in dict.fromkeys(m for _, m, _, _ in data):
        panels = [(q, y, p) for q, m, y, p in data if m == model and np.ptp(p) > 0]
        if not panels:                  # constant predictions (baselines): nothing to plot
            continue
        n_cols = 4
        n_rows = int(np.ceil(len(panels) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), squeeze=False)
        for ax, (questionnaire, y, p) in zip(axes.flat, panels):
            low, high = min(y.min(), p.min()), max(y.max(), p.max())
            margin = 0.05 * (high - low)
            lims = (low - margin, high + margin)
            ax.plot(lims, lims, color="grey", linestyle="--", linewidth=1, label="y = x")
            ax.scatter(p, y, s=25, color="tab:blue", zorder=3)
            slope, _, _, intercept = calibration(y, p)
            xs = np.array([p.min(), p.max()])
            ax.plot(xs, intercept + slope * xs, color="tab:red", linewidth=1.5, label="fit (slope {:.2f})".format(slope))
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect("equal")
            ax.set_title(questionnaire)
            ax.set_xlabel("Predicted score")
            ax.set_ylabel("True score")
            ax.legend(fontsize=8, loc="upper left")
        for ax in list(axes.flat)[len(panels):]:
            ax.axis("off")
        fig.suptitle("Calibration - " + model)
        fig.tight_layout()
        out = os.path.join(folder, "calibration_{}.png".format(model))
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print("Saved calibration plot to", out)


def main():
    # Every results folder of the dataset (one per method/parameters, created by 3_Test_models.py) is processed,
    # and a deviation_metrics.csv is written inside each of them
    folders = sorted({os.path.dirname(f) for f in
                      glob.glob(os.path.join("Results", DATASET_NAME, "**", "*_predictions.csv"), recursive=True)})
    if not folders:
        print("No *_predictions.csv found under", os.path.join("Results", DATASET_NAME))
    for folder in folders:
        print("\n=== " + folder)
        compute_folder(folder)


def leave_one_out_baselines(predictions):
    # Mean and median baselines computed from the true scores: each user is predicted with the mean (median) of the
    # other users, i.e. of the training users of its outer fold. Added only if the predictions file does not already
    # contain the baselines (Baseline_mean/Baseline_median, saved when all the models are run)
    if {"Baseline_mean", "Baseline_median"} & set(predictions["model"]):
        return []
    truth = predictions.drop_duplicates("user").set_index("user")["true"]
    rows = []
    for name, statistic in (("BaselineMean", np.mean), ("BaselineMedian", np.median)):
        for user, value in truth.items():
            others = truth.drop(user).values
            rows.append({"user": user, "model": name, "true": value,
                         "predicted": statistic(others), "train_mean": np.mean(others)})
    return [pd.DataFrame(rows)]


def pairwise_concordance(y, p, min_difference):
    # Fraction of user pairs whose true scores differ by at least min_difference that the predictions order correctly
    # (ties in the predictions count 0.5; 0.5 = random ordering)
    correct, pairs = 0.0, 0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if abs(y[i] - y[j]) >= min_difference:
                pairs += 1
                sign = np.sign((p[i] - p[j]) * (y[i] - y[j]))
                correct += 1.0 if sign > 0 else (0.5 if sign == 0 else 0.0)
    return correct / pairs if pairs else np.nan


def metrics_for(questionnaire, model, g):
    y = g["true"].values
    p = g["predicted"].values
    sd = y.std(ddof=1)
    z = (y - y.mean()) / sd
    high, low = z >= 1, z <= -1
    if np.ptp(p) > 0:
        rho, p_rho = spearmanr(p, y)
        p_rho = p_rho / 2 if rho > 0 else 1 - p_rho / 2
    else:                       # constant predictions: no ranking
        rho, p_rho = np.nan, np.nan
    auc_high, p_high = auc_and_p(high, p)
    auc_low, p_low = auc_and_p(low, -p)
    auc_dev, p_dev = auc_and_p(high | low, np.abs(p - g["train_mean"].values))
    slope, slope_low, slope_high, intercept = calibration(y, p)
    errors = np.abs(y - p)
    row = {
        "questionnaire": questionnaire, "model": model, "n_users": len(y),
        "n_high": int(high.sum()), "n_low": int(low.sum()),
        "MAE": errors.mean(),
        "spearman": rho, "p_spearman": p_rho,
        "AUC_high": auc_high, "p_high": p_high,
        "AUC_low": auc_low, "p_low": p_low,
        "AUC_dev": auc_dev, "p_dev": p_dev,
    }
    # MAE on the users whose true score deviates from the sample mean by at least k SD, and on the remaining ones
    for k in DEVIATION_LEVELS:
        deviant = np.abs(z) >= k
        row["n_dev_{}sd".format(k)] = int(deviant.sum())
        row["MAE_dev_{}sd".format(k)] = errors[deviant].mean() if deviant.any() else np.nan
        row["MAE_nondev_{}sd".format(k)] = errors[~deviant].mean() if (~deviant).any() else np.nan
    row["concordance_1sd"] = pairwise_concordance(y, p, sd)
    # AUC at clinical cut-offs (users above the cut-off vs the others, ranked by the predicted score)
    if questionnaire in CLINICAL_CUTOFFS:
        cutoff, strict = CLINICAL_CUTOFFS[questionnaire]
        above = y > cutoff if strict else y >= cutoff
        row["clinical_cutoff"] = "{}{}".format(">" if strict else ">=", cutoff)
        row["n_above_cutoff"] = int(above.sum())
        row["AUC_cutoff"], row["p_cutoff"] = auc_and_p(above, p)
    row.update({
        "bias": np.mean(p - y),
        "calib_slope": slope, "slope_CI_low": slope_low, "slope_CI_high": slope_high,
        "calib_intercept": intercept,
        "sd_ratio": np.std(p, ddof=1) / sd,
    })
    return row


def compute_folder(folder):
    rows = []
    plot_data = []
    for file in sorted(glob.glob(os.path.join(folder, "*_predictions.csv"))):
        questionnaire = os.path.basename(file).replace("_predictions.csv", "")
        predictions = pd.read_csv(file)
        predictions = pd.concat([predictions] + leave_one_out_baselines(predictions), ignore_index=True)
        for model, g in predictions.groupby("model", sort=False):
            rows.append(metrics_for(questionnaire, model, g))
            if model not in BASELINES:
                plot_data.append((questionnaire, model, g["true"].values, g["predicted"].values))
    df = pd.DataFrame(rows)
    out = os.path.join(folder, "deviation_metrics.csv")
    df.round(4).to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 12):
        print(df[["questionnaire", "model", "MAE", "spearman", "MAE_dev_1sd", "concordance_1sd"]].round(2).to_string(index=False))
    print("\nSaved to", out, "(all the metrics)")
    calibration_plots(folder, plot_data)


if __name__ == "__main__":
    main()
