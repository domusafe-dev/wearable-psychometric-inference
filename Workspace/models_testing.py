# This script does feature selection, feature normalization, model fitting and the nested cross-validation steps

import numpy as np
from sklearn.base import clone
from sklearn.feature_selection import r_regression
from sklearn.model_selection import KFold, LeaveOneOut, RepeatedKFold
from sklearn.preprocessing import StandardScaler


# Feature selection: keep the features whose absolute Pearson correlation with the target (computed on the
# training users only) is above the threshold. The threshold is chosen by an inner cross-validation among these values
# (0 = no feature selection, all features are used; 0.44 would correspond to p < 0.05 with 20 training subjects).
# If no feature exceeds the threshold, only the most correlated feature is used: the highest thresholds therefore
# select one or very few features.
FS_THRESHOLDS = [0, 0.1, 0.2, 0.3, 0.4]
FS_ABSOLUTE = True          # True: |r| > threshold (positive and negative correlations); False: r > threshold
INNER_FOLDS = 10            # folds of the inner cross-validation (on the training users only): an integer k for k-fold,
                            # or "LOO" for leave-one-out (one fold per training user, whatever their number)
INNER_REPEATS = 5           # k-fold only: the inner k-fold is repeated with this many different random splits and the
                            # errors are averaged (1 = a single k-fold); ignored with "LOO"
INNER_SEED = 0              # random seed of the inner split(s), for reproducibility


def featSelectionAdvanced(X, Y, threshold):
    """
    Returns the features to use. threshold=None or 0 means no feature selection (all features).
    If no feature passes the threshold, the single most correlated feature is kept, so the model can always be fitted.
    """
    if threshold is None or threshold == 0:
        return list(X.columns)
    scores = np.nan_to_num(r_regression(X, Y))    # constant features give NaN correlations
    if FS_ABSOLUTE:
        scores = np.abs(scores)
    features = [col for col, score in zip(X.columns, scores) if score > threshold]
    if len(features) == 0:
        features = [X.columns[int(np.argmax(scores))]]
    return features


def fit_predict(model, use_features, X_train, y_train, X_test, threshold):
    """
    Fits a fresh copy of the model on the training users and predicts the test users.
    Feature selection and z-score normalization are both fitted on the training users only (no leakage).
    Baselines (use_features=False) ignore the features and predict a constant (mean or median).
    Returns the predictions and the number of selected features.
    """
    model = clone(model)
    if not use_features:
        model.fit(np.zeros((len(y_train), 1)), y_train)
        return model.predict(np.zeros((len(X_test), 1))), 0

    features = featSelectionAdvanced(X_train, y_train, threshold)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[features])
    X_test_scaled = scaler.transform(X_test[features])
    model.fit(X_train_scaled, y_train)
    return model.predict(X_test_scaled), len(features)


def inner_cv_error(model, X, y, clip_range, threshold):
    """
    Mean absolute error of (model, threshold) estimated with an inner K-fold (optionally repeated, or leave-one-out) cross-validation on the training users only.
    Predictions are truncated to the questionnaire range, as in the final evaluation.
    """
    errors = []
    if INNER_FOLDS == "LOO":
        splitter = LeaveOneOut()    # deterministic: INNER_SEED is not used
    elif INNER_REPEATS > 1:
        splitter = RepeatedKFold(n_splits=INNER_FOLDS, n_repeats=INNER_REPEATS, random_state=INNER_SEED)
    else:
        splitter = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=INNER_SEED)
    for train_idx, test_idx in splitter.split(X):
        y_pred, _ = fit_predict(model, True, X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx], threshold)
        y_pred = np.clip(y_pred, clip_range[0], clip_range[1])
        errors.extend(np.abs(y.iloc[test_idx].values - y_pred))
    return np.mean(errors)


def choose_threshold(model, X, y, clip_range):
    # Inner CV choice of the feature-selection threshold for a given model
    errors = {t: inner_cv_error(model, X, y, clip_range, t) for t in FS_THRESHOLDS}
    return min(errors, key=errors.get)


def nested_threshold_fit_and_predict(model, train, test, clip_range):
    """
    Model fixed, feature-selection threshold chosen by the inner CV on the training users.
    Returns (true value, predicted value), the chosen threshold and the number of selected features.
    """
    threshold = choose_threshold(model, train["X"], train["Y"], clip_range)
    y_pred, n_features = fit_predict(model, True, train["X"], train["Y"], test["X"], threshold)
    return (test["Y"], y_pred[0]), threshold, n_features


def nested_two_stage_fit_and_predict(candidates, train, test, clip_range):
    """
    Two-stage nested cross-validation (both stages use only the training users):
      1) the model is chosen among the candidates with an inner CV using all the features (no feature selection);
      2) for the chosen model, the feature-selection threshold is chosen with an inner CV.
    Separating the two choices reduces the number of configurations compared at once (9 + 4 instead of 9 x 4 = 36),
    which makes the selection less sensitive to the noise of inner-CV estimates obtained on ~20 subjects.
    Returns (true value, predicted value), the chosen model name and the chosen threshold.
    """
    model_errors = {name: inner_cv_error(model, train["X"], train["Y"], clip_range, None) for name, model in candidates.items()}
    best_name = min(model_errors, key=model_errors.get)
    prediction, threshold, _ = nested_threshold_fit_and_predict(candidates[best_name], train, test, clip_range)
    return prediction, best_name, threshold


def nested_joint_fit_and_predict(candidates, train, test, clip_range):
    """
    Joint nested cross-validation (only the training users are used): every combination of model and
    feature-selection threshold is evaluated with the inner CV, and the combination with the lowest inner MAE is chosen.
    Unlike the two-stage version, models that work well only with few features (e.g. linear models) can be chosen,
    at the price of comparing more configurations at once (len(candidates) x len(FS_THRESHOLDS)).
    Returns (true value, predicted value), the chosen model name and the chosen threshold.
    """
    errors = {(name, t): inner_cv_error(model, train["X"], train["Y"], clip_range, t)
              for name, model in candidates.items() for t in FS_THRESHOLDS}
    best_name, threshold = min(errors, key=errors.get)
    y_pred, _ = fit_predict(candidates[best_name], True, train["X"], train["Y"], test["X"], threshold)
    return (test["Y"], y_pred[0]), best_name, threshold
