# This script runs the experiments on the dataset specified in the program

# Since we have n users we run n tests on each model, using one user as test every time (leave-one-subject-out).
# Every test gives back a couple (true value, predicted value); all the steps that learn something from the data
# (feature selection, normalization, threshold and model choice) use only the training users of that fold.
#
# Rows of the results files:
#   - one row per regressor: model fixed, feature-selection threshold chosen by an inner CV (nested CV)
#   - Baseline_mean / Baseline_median: constant prediction (mean / median score of the training users)
#   - NestedCV: two-stage nested CV, i.e. model chosen by an inner CV with all features, then its threshold
# The per-user predictions are also saved (<questionnaire>_predictions.csv), to compute further metrics
# (see deviation_metrics.py)

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.dummy import DummyRegressor

import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import compute_metrics
import models_testing as models_testing
import warnings
warnings.filterwarnings('ignore')   # otherwise lasso spams warnings because it doesn't converge


# Format: (name for print, sklearn model, whether the model uses the features)
# All models are regressors (scores are continuous values, not classes). Default scikit-learn parameters.
models = {
    0: ("All models + baselines + nested CV", None, None),
    1: ("KNN", KNeighborsRegressor(n_neighbors=5), True),
    2: ("Random Forest", RandomForestRegressor(random_state=42), True),    # random_state to always get the same results
    3: ("Decision Tree", DecisionTreeRegressor(random_state=42), True),    # also here to remove randomness
    4: ("Support Vector Machine linear", SVR(kernel='linear'), True),
    5: ("Support Vector Machine rbf", SVR(kernel='rbf'), True),
    6: ("Support Vector Machine poly", SVR(kernel='poly'), True),
    7: ("Linear Regression Base", LinearRegression(), True),
    8: ("Linear Regression Ridge", Ridge(), True),
    9: ("Linear Regression Lasso", Lasso(), True),
    10: ("Baseline: training-set mean", DummyRegressor(strategy="mean"), False),
    11: ("Baseline: training-set median", DummyRegressor(strategy="median"), False),
    12: ("Nested CV (two-stage): model chosen with all features, then its feature-selection threshold", None, None),
    13: ("Nested CV (joint): model and feature-selection threshold chosen together", None, None),
}
NESTED = 12
NESTED_JOINT = 13

# Number of questionnaires processed in parallel (one process per questionnaire). The results are identical to a
# sequential run, since every random step has a fixed seed. 1 = sequential.
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

# Models left out of the nested CV candidates (both two-stage and joint), e.g. {"RandomForest"} to make a test run faster.
# Leave it empty ( set() ) to use all the regressors. The name of the results folder reports the excluded models.
EXCLUDED_FROM_NESTED = set()

# These are used to name the rows of the results dataframes
models_names = {
    0: "All",
    1: "KNN",
    2: "RandomForest",
    3: "DecisionTree",
    4: "SvmLinear",
    5: "SvmRbf",
    6: "SvmPoly",
    7: "LinearRegression",
    8: "Ridge",
    9: "Lasso",
    10: "Baseline_mean",
    11: "Baseline_median",
    12: "NestedCV",
    13: "NestedCV",
}

# Candidate models for the nested cross-validation (all the regressors, not the baselines)
nested_candidates = {models_names[k]: models[k][1] for k in models
                     if models[k][2] and models_names[k] not in EXCLUDED_FROM_NESTED}


def chooseModel():
    print("Select the model to use:\n(numbers only, to change dataset and questionnaire go to the code)")
    for possible_choice in models.items():
        print(str(possible_choice[0]) + ")", possible_choice[1][0])
    print("Entering an invalid value closes the program")
    choice = int(input())
    if choice not in models.keys():
        print("Wrong choice")
        exit(0)
    return choice


def runTest(data, user_choice, X, y):
    predictions = []        # (true value, predicted value) for each test user
    details = []            # per-user record: prediction and choices made by the inner CV
    clip_range = compute_metrics.questionnaire_ranges[QUESTIONNAIRE]

    for i in range(len(data)):     # Run the test on user i
        train = {
            "X": X.loc[~X.index.isin([i])],
            "Y": y.loc[~y.index.isin([i])]
        }
        test = {
            "X": X.loc[[i]],
            "Y": y.loc[i]
        }
        chosen_model, threshold, n_features = models_names[user_choice], None, 0
        if user_choice == NESTED:
            prediction, chosen_model, threshold = models_testing.nested_two_stage_fit_and_predict(
                nested_candidates, train, test, clip_range)
        elif user_choice == NESTED_JOINT:
            prediction, chosen_model, threshold = models_testing.nested_joint_fit_and_predict(
                nested_candidates, train, test, clip_range)
        elif models[user_choice][2]:
            prediction, threshold, n_features = models_testing.nested_threshold_fit_and_predict(
                models[user_choice][1], train, test, clip_range)
        else:   # baselines
            y_pred, _ = models_testing.fit_predict(models[user_choice][1], False, train["X"], train["Y"], test["X"], None)
            prediction = (test["Y"], y_pred[0])
        predictions.append(prediction)
        details.append({
            "user": data.loc[i, "user"],
            "model": models_names[user_choice],
            "true": prediction[0],
            "predicted": float(np.clip(prediction[1], clip_range[0], clip_range[1])),
            "train_mean": train["Y"].mean(),
            "chosen_model": chosen_model,
            "threshold": threshold,
            "n_features": n_features,
        })

    # After the execution, calculate the metrics and print them to the terminal
    results, results_text = compute_metrics.calculate_metrics(predictions, QUESTIONNAIRE, y.min(), y.max())
    print("\n" + results_text + "\n")
    df_details = pd.DataFrame(details)
    if user_choice in (NESTED, NESTED_JOINT):
        print("Choices of the inner CV (model, threshold):",
              df_details.groupby(["chosen_model", "threshold"]).size().sort_values(ascending=False).to_dict())
    elif models[user_choice][2]:
        print("Thresholds chosen by the inner CV:", df_details["threshold"].value_counts().to_dict(),
              "- average number of features:", round(df_details["n_features"].mean(), 1))

    df_results = pd.DataFrame(results, index=[0])
    df_results["MODEL"] = models_names[user_choice]
    df_results = df_results.set_index("MODEL", drop=True)
    return df_results, df_details


# The main part of the code, separated from main to automate the test on all questionnaires
def main_loop(user_choice, datasets_path):
    # Read the dataset corresponding to the set questionnaire; users without a score for it are removed
    dataset_path = os.path.join(datasets_path, QUESTIONNAIRE, DATASET_NAME + ".csv")
    data = pd.read_csv(dataset_path).dropna().reset_index(drop=True)
    # Drop any index column (e.g. "Unnamed: 0"), so that it is never used as a feature
    data = data.drop(columns=[c for c in data.columns if c.startswith("Unnamed")])

    # Extract dependent and independent variables
    X = data[data.columns.difference(['user', QUESTIONNAIRE])]
    y = data[QUESTIONNAIRE]     # The value to predict is the questionnaire score
    print("Users:", len(data), "- Features:", X.shape[1])

    # Models to run: all of them (choice 0) or only the selected one. In both cases the results are saved
    models_to_run = [k for k in models.keys() if k != 0] if user_choice == 0 else [user_choice]
    df_results = pd.DataFrame()
    df_predictions = pd.DataFrame()
    for model in models_to_run:
        print("\nModel:", models[model][0])
        df_partial, df_details = runTest(data, model, X, y)
        df_results = pd.concat([df_results, df_partial], axis=0)
        df_predictions = pd.concat([df_predictions, df_details], axis=0, ignore_index=True)

    # If the questionnaire cannot be split into three classes, the following columns do not matter:
    if QUESTIONNAIRE not in compute_metrics.tresholds:
        df_results = df_results.drop(columns=["correct_labels_total", "wrong_labels_total", "very_wrong_labels_total"], errors="ignore")

    out_dir = results_dir(user_choice)
    os.makedirs(out_dir, exist_ok=True)
    results_file = os.path.join(out_dir, QUESTIONNAIRE)
    df_results.to_csv(results_file + ".csv")
    df_results.to_excel(results_file + ".xlsx")
    df_predictions.to_csv(results_file + "_predictions.csv", index=False)
    print("The results have been saved to", out_dir, "\n")


def results_dir(user_choice):
    """
    Folder where the results are saved, named after the method and its parameters, e.g.
    Results/train_set_v6_clean/NestedCV-2stage_inner10fold_fs-absr-thr0.1-0.2-0.3-0.44
    so that runs with different settings do not overwrite each other.
    """
    if user_choice == 0:
        method = "AllModels"
    elif user_choice == NESTED:
        method = "NestedCV-2stage"
    elif user_choice == NESTED_JOINT:
        method = "NestedCV-joint"
    else:
        method = models_names[user_choice]
    if models_testing.INNER_FOLDS == "LOO":
        inner = "LOO"
    elif models_testing.INNER_REPEATS > 1:
        inner = "{}fold-x{}rep".format(models_testing.INNER_FOLDS, models_testing.INNER_REPEATS)
    else:
        inner = "{}fold".format(models_testing.INNER_FOLDS)
    fs = "absr" if models_testing.FS_ABSOLUTE else "r"
    thresholds = "-".join(str(t) for t in models_testing.FS_THRESHOLDS)
    excluded = ""
    if models_testing.INNER_FOLDS != "LOO" and models_testing.INNER_SEED != 0:
        excluded += "_seed{}".format(models_testing.INNER_SEED)    # the default seed (0) is not written in the folder name
    if user_choice in (0, NESTED, NESTED_JOINT) and EXCLUDED_FROM_NESTED:
        excluded += "_no-" + "-".join(sorted(EXCLUDED_FROM_NESTED))
    return os.path.join(os.getcwd(), "Results", DATASET_NAME,
                        "{}_inner{}_fs-{}-thr{}{}".format(method, inner, fs, thresholds, excluded))


def run_questionnaire(questionnaire, user_choice, datasets_path, dataset_name):
    # Runs all the tests of one questionnaire. Used both sequentially and in the parallel worker processes, which do
    # not execute the "__main__" section and therefore receive the dataset name as an argument
    global QUESTIONNAIRE, DATASET_NAME
    QUESTIONNAIRE = questionnaire
    DATASET_NAME = dataset_name
    print("\n\nQuestionnaire:", questionnaire + "\n")
    main_loop(user_choice, datasets_path)
    return questionnaire


def main():
    do_all_questionnaires = True        # Set to true to test all questionnaires

    datasets_path = os.path.join(os.getcwd(), "Datasets")
    # All the names of the questionnaires available in the datasets folder (only those used in the paper)
    questionnaires = [entry for entry in sorted(os.listdir(datasets_path))
                      if os.path.isdir(os.path.join(datasets_path, entry)) and entry in compute_metrics.questionnaire_ranges]

    # Choose the model to use
    user_choice = chooseModel()
    print("\nDataset:", DATASET_NAME)

    if not do_all_questionnaires:
        run_questionnaire(QUESTIONNAIRE, user_choice, datasets_path, DATASET_NAME)
    elif N_JOBS <= 1:
        for questionnaire in questionnaires:
            run_questionnaire(questionnaire, user_choice, datasets_path, DATASET_NAME)
    else:
        # One process per questionnaire ("spawn" works the same way on Windows, macOS and Linux).
        # The printed output of the questionnaires is interleaved; the saved results are not affected.
        print("Running {} questionnaires on {} parallel processes".format(len(questionnaires), N_JOBS))
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=N_JOBS, mp_context=context) as executor:
            futures = {executor.submit(run_questionnaire, q, user_choice, datasets_path, DATASET_NAME): q
                       for q in questionnaires}
            for future in as_completed(futures):
                print(">>> Finished:", future.result())     # re-raises here any error of the worker process


# Define global variables
if __name__ == "__main__":
    # Section of variables to set to change the tests
    DATASET_NAME = "train_set_v6_clean" # The dataset name without extension, used throughout the code
    QUESTIONNAIRE = "STAI2"             # If do_all_questionnaires is False, set the questionnaire here
    main()
