# Assisting the Early Detection of Mental Disorders through Wearables and Large Language Models

This repository contains the code of the **psychometric score inference module** described in the paper
*"Assisting the Early Detection of Mental Disorders through Wearables and Large Language Models"* (submitted).
The code preprocesses wearable data (heart rate, inter-beat intervals, actigraphy and sleep), extracts the features,
and estimates the scores of eleven psychometric questionnaires with a nested cross-validation, comparing the results
with two simple baselines.


## Dataset

The experiments use the **MMASH dataset** (Multilevel Monitoring of Activity and Sleep in Healthy people), available on
PhysioNet: **https://physionet.org/content/mmash/1.0.0/**

MMASH provides 24 hours of continuous beat-to-beat heart data, triaxial accelerometer data, sleep quality, physical
activity and psychological questionnaires for 22 healthy participants. The dataset is not included in this repository.
If you use it, please cite:

> Rossi, A., Da Pozzo, E., Menicagli, D., Tremolanti, C., Priami, C., Sirbu, A., Clifton, D., Martini, C., & Morelli,
> D. (2020). Multilevel Monitoring of Activity and Sleep in Healthy People (version 1.0.0). PhysioNet.
> https://doi.org/10.13026/cerq-fc86

> Rossi, A., Da Pozzo, E., Menicagli, D., Tremolanti, C., Priami, C., Sirbu, A., Clifton, D. A., Martini, C., &
> Morelli, D. (2020). Multilevel Monitoring of Activity and Sleep in Healthy People. *Data*, 5(4), 91.
> https://doi.org/10.3390/data5040091

> Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource
> for complex physiologic signals. *Circulation*, 101(23), e215-e220. https://doi.org/10.1161/01.CIR.101.23.e215


## Requirements

Tested with Python 3.8.10.

1. Install [Python 3.8.10](https://www.python.org/downloads/release/python-3810/).
2. Create a virtual environment with [`venv`](https://docs.python.org/3/library/venv.html) and activate it
   (if you do not call it `.venv`, add its name to `.gitignore`).
3. With the virtual environment active, install the requirements:
   ```
   pip install -r requirements.txt
   ```
4. Download the MMASH dataset from [PhysioNet](https://physionet.org/files/mmash/1.0.0/MMASH.zip?download) and
   extract the `DataPaper` folder inside the `Workspace` folder.

All the scripts must be run from the `Workspace` folder.


## Reproducing the results

Run the following scripts in order. Every other script in the `Workspace` folder is called by them.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `1_Preprocess_all.py` | Preprocesses the actigraphy and RR data (artefact removal, interpolation) | `*-processed.csv` files in each user folder of `DataPaper` |
| 2 | `2_Create_datasets.py` | Extracts the 278 features (28 computed on the whole recording and 250 on 25 one-hour windows) and creates one training set per questionnaire | `Datasets/<questionnaire>/` |
| 3 | `3_Test_models.py` | Runs the leave-one-subject-out evaluation; choose option **12** (two-stage nested cross-validation) to reproduce the experiments of the submitted paper  | `Results/train_set_v6_clean/<method and parameters>/` |
| 4 | `deviation_metrics.py` | Computes the MAE on all users and on the users whose score deviates by at least 1 SD from the sample mean, for the model and for the mean and median baselines | `deviation_metrics.csv` in each results folder |
| 5 | `4_Feature_correlations.py` | Analysis of the associations between features and scores, with a permutation test | `Results/train_set_v6_clean/FeatureCorrelations_pearson_all-features_perm2000_thr0.44/` |

With the default settings, the results of step 3 are saved in
`Results/train_set_v6_clean/NestedCV-2stage_inner10fold-x5rep_fs-absr-thr0-0.1-0.2-0.3-0.4/`.
The name of the results folder reports the method and its parameters, so that runs with different settings do not
overwrite each other.

### Users

Users 11 (no sleep data) and 4 (physiologically implausible heart rate variability values, indicating artefacts in the
RR recording) are excluded, so the final sample comprises 20 users. User 7 did not complete the STAI-Y 2 questionnaire,
so 19 users are used for that questionnaire.

### Evaluation protocol

For each test user (leave-one-subject-out), every data-dependent step is performed on the training users only:

- the features are standardized (z-score) with the mean and standard deviation of the training users;
- the regressor is chosen among nine scikit-learn regressors (k-nearest neighbors, random forest, decision tree,
  SVR with linear, RBF and polynomial kernels, linear regression, Ridge, Lasso), with default parameters, by an inner
  10-fold cross-validation repeated five times, using all the features;
- for the chosen regressor, the feature-selection threshold τ ∈ {0, 0.1, 0.2, 0.3, 0.4} on the absolute Pearson
  correlation with the score is chosen by the same inner cross-validation (τ = 0 uses all the features);
- the final model is fitted on all the training users and its prediction is truncated to the questionnaire range.

The baselines predict the mean and the median score of the training users.

### Settings

The main settings are constants at the beginning of the scripts:

- `models_testing.py`: `FS_THRESHOLDS`, `INNER_FOLDS` (an integer for k-fold or `"LOO"`), `INNER_REPEATS`,
  `INNER_SEED`;
- `3_Test_models.py`: `N_JOBS` (questionnaires processed in parallel; the results are identical to a sequential run)
  and `EXCLUDED_FROM_NESTED` (regressors left out of the nested cross-validation);
- `compute_metrics.py`: `questionnaire_ranges` (score range of each questionnaire).



## Third-party code

The files `Workspace/function_code/HRV_analysis.py`, `Workspace/function_code/circadian.py` and
`Workspace/function_code/open_data.py` are reused from the repository of the MMASH dataset by Alessio Rossi
([rossialessio/mmash](https://github.com/rossialessio/mmash)).
