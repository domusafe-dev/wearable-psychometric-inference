# Script to be executed after all train sets with the STAI2 values have been created: for each questionnaire it creates
# a variant of the train set where the STAI2 column is replaced by the scores of that questionnaire

import function_code.open_data as open_data
import utilities.library as lib
import pandas as pd
import os


# Minimum possible score of each questionnaire (lower values mean a missing answer).
# PSQI and Daily stress are not listed because 0 is a valid score for them.
# PANAS: each of the 5 administrations ranges from 10 to 50 (checked in create_variants)
MIN_VALID_SCORE = {
    "MEQ": 16,
    "STAI1": 20,
    "STAI2": 20,
    "BISBAS_bis": 7,
    "BISBAS_reward": 5,
    "BISBAS_drive": 4,
    "BISBAS_fun": 4,
}


def save_to_csv(datasets_path, column, dataset, df_dataset):
    # Each dataset variant gets its own folder
    os.makedirs(datasets_path + column, exist_ok=True)
    # index=False: otherwise pandas writes the row index as an unnamed column ("Unnamed: 0"),
    # which would then be read back and used as an extra (meaningless) feature
    df_dataset.to_csv(datasets_path + column + "/" + dataset, index=False)
    

def create_variants(questionnaire_path, users):
    # Setting the paths and datasets to be changed
    datasets_path = os.getcwd() + "/Datasets/"
    datasets_to_change = ["train_set_v5_clean.csv", "train_set_v6_clean.csv"]
    panas_pos_columns = ["panas_pos_10", "panas_pos_14", "panas_pos_18", "panas_pos_22", "panas_pos_9+1"]
    panas_neg_columns = ["panas_neg_10", "panas_neg_14", "panas_neg_18", "panas_neg_22", "panas_neg_9+1"]
    
    # Questionnaire scores of all users, one row per user.
    # replace_na=False: a score of 0 is a valid value for some questionnaires (PSQI, Daily stress) and must be kept;
    # for the others, a value below the minimum possible score (e.g. 0) means that the questionnaire was not filled in
    df_questionnaire = open_data.create_dataset(questionnaire_path, users, 'questionnaire', replace_na=False).reset_index()
    for column in df_questionnaire.columns:
        if column == "user":
            continue
        minimum = 10 if column.startswith("panas_") else MIN_VALID_SCORE.get(column)
        if minimum is None:
            continue
        invalid = df_questionnaire[column] < minimum
        if invalid.any():
            print("  {}: value below the minimum possible score ({}) treated as missing for {}".format(
                column, minimum, list(df_questionnaire.loc[invalid, "user"])))
            df_questionnaire.loc[invalid, column] = float("nan")
    df_questionnaire["panas_pos_mean"] = df_questionnaire[panas_pos_columns].mean(axis=1).round(0)
    df_questionnaire["panas_neg_mean"] = df_questionnaire[panas_neg_columns].mean(axis=1).round(0)
    targets = [c for c in df_questionnaire.columns if c != "user" and not c.startswith("panas_")] + ["panas_pos_mean", "panas_neg_mean"]
    
    # For each dataset, create the variants where the STAI2 column is replaced by another questionnaire column.
    # IMPORTANT: the scores are joined to the feature vectors by user id (merge on "user"), not by row position,
    # because the two tables contain different users in a different order
    for dataset in datasets_to_change:
        df_dataset = pd.read_csv(datasets_path + dataset).drop(columns=["STAI2"])
        df_dataset = df_dataset.drop(columns=[c for c in df_dataset.columns if c.startswith("Unnamed")])
        for column in targets:
            df_variant = df_dataset.merge(df_questionnaire[["user", column]], on="user", how="left", validate="one_to_one")
            n_missing = df_variant[column].isna().sum()
            if n_missing > 0:
                print("  {} - {}: no score for {}".format(dataset, column, list(df_variant.loc[df_variant[column].isna(), "user"])))
            save_to_csv(datasets_path, column, dataset, df_variant)
                
    print("Done!")


if __name__=="__main__":
    questionnaire_path, users = lib.get_path_and_users("questionnaire")
    create_variants(questionnaire_path, users)
