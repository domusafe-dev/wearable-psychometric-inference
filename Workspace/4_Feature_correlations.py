# Analysis of feature-score associations (Section 4.2.4 and Fig. 6 of the paper).
# For each questionnaire, computes the Pearson correlation between each of the 278 features and the questionnaire
# score, on the same users used in the experiments (Datasets/<questionnaire>/train_set_v6_clean.csv; users without a
# score for a questionnaire are removed). The observed correlations are compared with a null distribution obtained by
# randomly permuting the questionnaire scores across the users N_PERMUTATIONS times. Two statistics are considered:
#   - the strongest absolute correlation among all the features (max-statistic test, which accounts for the number
#     of tested features): p_max = fraction of permutations whose strongest correlation is >= the observed one;
#   - the number of features with |r| > R_THRESHOLD (0.44 = threshold for p < 0.05 with 20 users):
#     p_count = fraction of permutations with at least as many correlated features as observed.
#
# Run after 2_Create_datasets.py. Output folder:
#   Results/train_set_v6_clean/FeatureCorrelations_pearson_all-features_perm2000_thr0.44/
#     feature_correlations_summary.csv   the two statistics, their chance levels and p-values per questionnaire
#     all_correlations.csv               Pearson r of every (questionnaire, feature) pair
#     feature_correlations.pdf / .png    Fig. 6 of the paper

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import compute_metrics

DATASET_NAME = "train_set_v6_clean"
N_PERMUTATIONS = 2000
R_THRESHOLD = 0.44
SEED = 0

QUESTIONNAIRE_LABELS = {
    "Pittsburgh": "PSQI", "Daily_stress": "DSI", "MEQ": "MEQ", "STAI1": "STAI-Y 1", "STAI2": "STAI-Y 2",
    "BISBAS_bis": "BIS", "BISBAS_drive": "BAS Drive", "BISBAS_reward": "BAS Reward", "BISBAS_fun": "BAS Fun",
    "panas_pos_mean": "PANAS pos", "panas_neg_mean": "PANAS neg",
}

# Questionnaires on which the nested cross-validation outperforms both the mean and the median baselines on the
# deviating users (Table 2 of the paper); used only to fill the markers of the figure
OUTPERFORMS_BASELINES = {"Pittsburgh", "Daily_stress", "STAI2", "BISBAS_drive", "BISBAS_reward", "BISBAS_fun",
                         "panas_pos_mean"}

# Questionnaire shown in panel (c), together with its most correlated feature
EXAMPLE_QUESTIONNAIRE = "Pittsburgh"

BLUE, GREY, TXT, TXT2 = "#257de0", "#8c8c8c", "#191919", "#666666"


def feature_label(feature):
    # Readable name of the hourly features (e.g. DvSt_HR_1_23 -> SD of heart rate, 23:00-24:00 (bpm))
    names = {"DvSt_HR": ("SD of heart rate", "bpm"), "Mean_HR": ("Mean heart rate", "bpm"),
             "Mean_VM": ("Mean vector magnitude", None), "DvSt_VM": ("SD of vector magnitude", None),
             "Steps": ("Steps", None), "Mean": ("Mean IBI", "s"), "DvSt": ("SD of IBI", "s"),
             "Kurtosis": ("Kurtosis of IBI", None), "Skew": ("Skewness of IBI", None), "SampEn": ("SampEn of IBI", None)}
    match = re.match(r"(.+)_(\d+)_(\d+)$", feature)
    if not match or match.group(1) not in names:
        return feature
    name, unit = names[match.group(1)]
    hour = int(match.group(3))
    label = "{}, {:02d}:00\u2013{:02d}:00".format(name, hour, (hour + 1) % 24 if hour < 23 else 24)
    return label + (" ({})".format(unit) if unit else "")


def correlations(Z, y):
    # Pearson correlation between every standardized feature (columns of Z) and y
    yz = (y - y.mean()) / y.std(ddof=1)
    return Z.T @ yz / (len(y) - 1)


def analyse(datasets_path, questionnaire, rng):
    data = pd.read_csv(os.path.join(datasets_path, questionnaire, DATASET_NAME + ".csv"))
    data = data.drop(columns=[c for c in data.columns if c.startswith("Unnamed")])
    data = data.dropna(subset=[questionnaire]).reset_index(drop=True)
    X = data.drop(columns=["user", questionnaire]).astype(float)
    X = X.loc[:, X.std() > 0]                                   # constant features have no correlation
    y = data[questionnaire].values.astype(float)
    Z = ((X - X.mean()) / X.std()).values

    r = correlations(Z, y)
    abs_r = np.abs(r)
    null = np.abs(np.array([correlations(Z, rng.permutation(y)) for _ in range(N_PERMUTATIONS)]))
    null_max = null.max(axis=1)
    null_count = (null > R_THRESHOLD).sum(axis=1)
    max_r, count = abs_r.max(), int((abs_r > R_THRESHOLD).sum())
    return {
        "questionnaire": questionnaire, "n_users": len(y), "n_features": X.shape[1],
        "max_abs_r": max_r, "top_feature": X.columns[abs_r.argmax()],
        "max_abs_r_chance_95th": np.percentile(null_max, 95), "p_max": (null_max >= max_r).mean(),
        "n_features_above_thr": count, "count_chance_mean": null_count.mean(),
        "count_chance_95th": np.percentile(null_count, 95), "p_count": (null_count >= count).mean(),
        "_r": pd.Series(r, index=X.columns), "_null_max": null_max, "_null_count": null_count, "_X": X, "_y": y,
    }


def plot(results, out_dir):
    order = sorted(results, key=lambda q: (q not in OUTPERFORMS_BASELINES, -results[q]["max_abs_r"]))
    n_filled = sum(q in OUTPERFORMS_BASELINES for q in order)
    plt.rcParams.update({"font.size": 11.7, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "xtick.color": TXT2,
                         "ytick.color": TXT, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    ypos = np.arange(len(order))[::-1]
    panels = [(axes[0], "max_abs_r", "_null_max", "Strongest |r| among all features", "(a) Strongest single correlation"),
              (axes[1], "n_features_above_thr", "_null_count", "Number of features with |r| > {}".format(R_THRESHOLD),
               "(b) Number of correlated features")]
    for ax, key, null_key, xlabel, title in panels:
        for yp, q in zip(ypos, order):
            res = results[q]
            lo, hi = np.percentile(res[null_key], 2.5), np.percentile(res[null_key], 95)
            ax.plot([lo, hi], [yp, yp], color="#d9d9d9", lw=7, solid_capstyle="butt", zorder=1)
            ax.plot([hi, hi], [yp - 0.32, yp + 0.32], color=GREY, lw=1.2, zorder=2)
            ax.scatter(res[key], yp, s=60, zorder=3, facecolor=BLUE if q in OUTPERFORMS_BASELINES else "white",
                       edgecolor=BLUE, linewidth=1.6)
        ax.set_yticks(ypos)
        ax.set_yticklabels([QUESTIONNAIRE_LABELS.get(q, q) for q in order])
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=13, color=TXT)
        if 0 < n_filled < len(order):
            ax.axhline(ypos[n_filled - 1] - 0.5, color="#e0e0e0", lw=0.8)
        ax.grid(axis="x", color="#efefef")
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[1].set_yticklabels([])
    axes[0].set_xlim(0.3, 0.85)
    axes[1].set_xlim(left=0)

    # (c) Example questionnaire vs its most correlated feature
    res = results[EXAMPLE_QUESTIONNAIRE]
    x, y = res["_X"][res["top_feature"]].values, res["_y"]
    ax = axes[2]
    ax.scatter(x, y, s=24, marker="D", color="#4d4d4d", edgecolor="white", linewidth=0.8, zorder=3, label="Participant")
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 2)
    ax.plot(xs, intercept + slope * xs, color="#4d4d4d", lw=1.3, ls="--", label="Linear fit")
    ax.legend(loc="upper left", frameon=False, fontsize=12.3, handlelength=1.5, handletextpad=0.4)
    ax.set_xlabel(feature_label(res["top_feature"]))
    label = QUESTIONNAIRE_LABELS.get(EXAMPLE_QUESTIONNAIRE, EXAMPLE_QUESTIONNAIRE)
    ax.set_ylabel(label + " score")
    ax.set_title("(c) {} vs. strongest feature (r = {:.2f})".format(label, np.corrcoef(x, y)[0, 1]),
                 loc="left", fontsize=13, color=TXT)
    ax.grid(color="#efefef")
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    fill_handles = [
        Line2D([], [], marker="o", ls="", color=BLUE, mfc=BLUE, ms=9,
               label="Filled: questionnaires on which our approach outperforms\n"
                     "both baselines on deviating participants (Table 2)"),
        Line2D([], [], marker="o", ls="", color=BLUE, mfc="white", mew=1.6, ms=9,
               label="Hollow: questionnaires with no improvement\nover the baselines")]
    chance_handles = [Line2D([], [], color="#d9d9d9", lw=7,
                             label="Values obtained by permuting the scores\n{:,} times (tick: 95th percentile;\n"
                                   "markers beyond it are above chance)".format(N_PERMUTATIONS))]
    legends = [fig.legend(handles=fill_handles, loc="upper left", bbox_to_anchor=(0.02, 0.16), frameon=False,
                          fontsize=13, title="Marker fill", title_fontsize=13),
               fig.legend(handles=chance_handles, loc="upper left", bbox_to_anchor=(0.6, 0.16), frameon=False,
                          fontsize=13, title="Chance level", title_fontsize=13)]
    for legend in legends:
        legend.get_title().set_fontweight("bold")
        legend._legend_box.align = "left"      # left-aligned title (works with all matplotlib versions)
    fig.tight_layout(rect=(0, 0.21, 0.99, 1), w_pad=3.5)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(out_dir, "feature_correlations." + ext), dpi=600 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def main():
    datasets_path = os.path.join(os.getcwd(), "Datasets")
    out_dir = os.path.join(os.getcwd(), "Results", DATASET_NAME,
                           "FeatureCorrelations_pearson_all-features_perm{}_thr{}".format(N_PERMUTATIONS, R_THRESHOLD))
    os.makedirs(out_dir, exist_ok=True)

    questionnaires = [q for q in sorted(os.listdir(datasets_path))
                      if os.path.isdir(os.path.join(datasets_path, q)) and q in compute_metrics.questionnaire_ranges]
    results = {}
    for questionnaire in questionnaires:
        print("Analysing", questionnaire, "...")
        # One generator per questionnaire, so that the results do not depend on the order of the questionnaires
        results[questionnaire] = analyse(datasets_path, questionnaire, np.random.default_rng(SEED))

    summary = pd.DataFrame([{k: v for k, v in res.items() if not k.startswith("_")} for res in results.values()])
    summary.round(4).to_csv(os.path.join(out_dir, "feature_correlations_summary.csv"), index=False)
    all_r = pd.concat({q: res["_r"] for q, res in results.items()}, names=["questionnaire", "feature"])
    all_r.rename("pearson_r").round(4).to_csv(os.path.join(out_dir, "all_correlations.csv"))
    plot(results, out_dir)

    pd.set_option("display.width", 200)
    print("\n" + summary.round(3).to_string(index=False))
    print("\nResults saved in", out_dir)


if __name__ == "__main__":
    main()
