# This script extracts the features mentioned in the paper and creates the train sets

import os
import numpy as np
import pandas as pd
import functools
import function_code.open_data as open_data
import function_code.HRV_analysis as HRV_analysis
import function_code.circadian as circadian
import utilities.library as lib
import warnings
warnings.filterwarnings("ignore")

# Users excluded from train_set_v5/v6 because of corrupted data (reason printed when the datasets are created)
EXCLUDED_USERS = {
    "user_4": "physiologically implausible HRV values (RMSSD ~451 ms, HF power ~28000 ms^2, >20 SD above the other users), "
              "indicating artefacts in the RR recording",
}


def compute_rmssd(group):
    # Calculate successive differences
    diff = group['ibi_s'].diff().dropna()   # Removes NaN elements
    # Square each difference
    diff_squared = diff ** 2
    # Calculate the mean of squared differences
    mean_squared_diff = diff_squared.mean()
    # Calculate the square root of the mean obtained
    rmssd = mean_squared_diff ** 0.5
    return rmssd


def compute_ratio(group):
    # Calculate successive differences
    diff = group['ibi_s'].diff().dropna()   # Removes NaN elements
    # Find differences greater than 50 ms
    diff_greater_than_50 = diff[abs(diff) > 0.05]
    # Calculate the total number of IBI
    total_IBIs = len(group)
    # Calculate the number of successive IBI pairs that differ by more than 50 ms
    num_pairs_diff_greater_than_50 = len(diff_greater_than_50)
    # Calculate the required ratio
    ratio = num_pairs_diff_greater_than_50 / total_IBIs
    return ratio


def compute_freq(group):
    nn_intervals = list(1000 * group['ibi_s'].dropna().values)
    freq, psd = HRV_analysis._get_freq_psd_from_nn_intervals(nn_intervals=nn_intervals, sampling_frequency = 7)

    vlf_indexes = np.logical_and(freq >= 0.003, freq < 0.04)
    lf_indexes = np.logical_and(freq >= 0.04, freq < 0.15)
    hf_indexes = np.logical_and(freq >= 0.15, freq < 0.40)

    vlf_power = np.trapz(psd[vlf_indexes], freq[vlf_indexes])
    lf_power = np.trapz(psd[lf_indexes], freq[lf_indexes])
    hf_power = np.trapz(psd[hf_indexes], freq[hf_indexes])
    total_power = np.trapz(psd, freq)

    return {"vlf": vlf_power, "lf": lf_power, "hf": hf_power, "total_power": total_power}


def compute_sd(group):
    nn_intervals = list(1000 * group['ibi_s'].dropna().values)
    diff_nn_intervals = np.diff(nn_intervals)
    sd1 = np.sqrt(np.std(diff_nn_intervals, ddof=1) ** 2 * 0.5)
    sd2 = np.sqrt(2 * np.std(nn_intervals, ddof=1) ** 2 - 0.5 * np.std(diff_nn_intervals, ddof=1) ** 2)
    # SD1/SD2 is multiplied by 10 (the scale does not matter, since the features are standardized)
    return {"SD1": sd1, "SD2": sd2, "SD1/SD2": (sd1/sd2)*10}


def compute_anomalies_percentage(group):
    n_anomalies = len(group[group["Anomaly"] == True].index)
    cond_inclinometer_1 = group['Inclinometer Sitting'] == 1.0
    cond_inclinometer_2 = group['Inclinometer Lying'] == 1.0
    rows_while_sitting_or_lying = len(group[cond_inclinometer_1 | cond_inclinometer_2].index)
    anomalies_percentage = round((n_anomalies / rows_while_sitting_or_lying) * 100, 2)
    return anomalies_percentage


def compute_mesor(group):
    # MESOR (Midline Estimating Statistic Of Rhythm): in the single-component cosinor model
    # y(t) = A * sin(2*pi*t/24h + phase) + offset fitted by circadian.fit_sin, the MESOR is the
    # rhythm-adjusted mean, i.e. the offset term (it does not depend on amplitude or phase)
    return group['offset']

def time_to_seconds(time, day):
    seconds = float(time.split(':')[0])*60*60 + float(time.split(':')[1])*60 + float(time.split(':')[2])
    if (day != 1):
        seconds += 24*60*60
    return seconds

def compute_sinusoid_data(group):
    # Time in seconds from midnight of the first day (the times of the second day are increased by 24 hours)
    group['timestamp'] = [time_to_seconds(time, day) for time, day in zip(group['time'], group['day'])]

    # Compute Heart Rate values from ibi
    group['hr'] = [60/ibi for ibi in group['ibi_s']]
    group = group.dropna()
    
    # Fit single component cosinor curves
    res = circadian.fit_sin(group['timestamp'], group['hr'].rolling(60, min_periods=1).mean())
    
    del res["r2"]
    del res["tt"]
    del res["ff"]
    
    return res


# Dataset versions is a list that contains the versions of the dataset to create
def create_dataset(path, users, use_processed_data, dataset_versions):
    os.makedirs(os.getcwd() + "/Datasets", exist_ok=True)

    count_anomalies = False
    if 4 in dataset_versions or 5 in dataset_versions or 6 in dataset_versions:
        count_anomalies = True
    
    if count_anomalies:     # Loaded first, so that the script stops immediately if 1_Preprocess_all.py was not run
        print("Loading actigraph data...")
        df_actigraph = open_data.create_dataset(path, users, 'Actigraph-processed').reset_index()
        print("Counting anomalies...")
        df_anomalies = df_actigraph.groupby("user").apply(compute_anomalies_percentage).rename('Anomalies')
    
    # It is better to have cleaned the data beforehand

    print("Loading RR data...")
    
    rr_dataset = 'RR-processed' if use_processed_data else 'RR'
    df_rr = open_data.create_dataset(path, users, rr_dataset).reset_index()
    
    df_rr = df_rr[['user', 'ibi_s', 'time', 'day']]
    
    # Filter ectopic beats (those with a distance < 0.3 / > 2 seconds from the previous one)
    df_rr['ibi_s'] = [x if x<2 else np.nan for x in df_rr['ibi_s']]
    df_rr['ibi_s'] = [x if x>0.3 else np.nan for x in df_rr['ibi_s']]
    
    
    print("Calculating HR_mean...")
    df_hr = df_rr.copy()
    # Heart rate in beats per minute, multiplied by 10 (the scale does not matter, since the features are standardized)
    df_hr['ibi_s'] = 60 / df_hr["ibi_s"] * 10
    df_hr_mean = df_hr.groupby("user").mean().rename(columns={"ibi_s": "HR_mean"})
    
    
    print("Calculating RMSSD...")
    df_rmssd = df_rr.groupby('user').apply(compute_rmssd).rename('RMSSD') * 1000
    

    print("Calculating SDNN...")
    df_std = df_rr.groupby("user").std().rename(columns={"ibi_s": "SDNN"}) * 1000
    

    print("Calculating PNN50...")
    df_pnn50 = df_rr.groupby('user').apply(compute_ratio).rename('PNN50') * 100
    

    print("Calculating frequencies...")
    freq_data = df_rr.groupby("user").apply(compute_freq)
    df_freq = pd.DataFrame(freq_data.tolist(), index=freq_data.index)
    

    print("Calculating SD1 and SD2...")
    SD_data = df_rr.groupby('user').apply(compute_sd)
    df_SD = pd.DataFrame(SD_data.tolist(), index=SD_data.index)


    print("Calculating sinusoid data...")
    df_sinusoid = df_rr.copy()
    sinusoid_data = df_sinusoid.groupby('user').apply(compute_sinusoid_data)
    df_sinusoid = pd.DataFrame(sinusoid_data.tolist(), index=sinusoid_data.index)
    df_sinusoid['MESOR'] = df_sinusoid.apply(compute_mesor, axis=1).rename('MESOR')
    del df_sinusoid['phase']
    del df_sinusoid['offset']
    
    
    if 6 in dataset_versions:   # only train_set_v6 has the sleep and hourly features (created by extract_sleep_features.py)
        print("Retrieving sleep and hourly features...")
        df_sleep = pd.read_csv(os.getcwd() + "/Datasets/sleep_features.csv").drop(columns=["STAI2"])


    print("Retrieving STAI2 values...")
    df_stai2 = open_data.create_dataset(path, users, 'questionnaire').reset_index()[['user',"STAI2"]]


    print("Merging dataframes and saving to file...")
    dfs1 = [df_hr_mean, df_rmssd, df_std, df_pnn50, df_stai2]
    dfs2 = [df_hr_mean, df_rmssd, df_std, df_pnn50, df_freq, df_SD, df_stai2]
    dfs3 = [df_hr_mean, df_rmssd, df_std, df_pnn50, df_freq, df_stai2]
    datasets = [dfs1, dfs2, dfs3]
    if count_anomalies:
        dfs4 = [df_hr_mean, df_rmssd, df_std, df_pnn50, df_freq, df_SD, df_anomalies, df_sinusoid, df_stai2]
        datasets.append(dfs4)
        dfs5 = dfs4     # Set 5 is the same as set 4, but users with missing values are removed
        datasets.append(dfs5)
        if 6 in dataset_versions:
            dfs6 = [df_hr_mean, df_rmssd, df_std, df_pnn50, df_freq, df_SD, df_anomalies, df_sinusoid, df_stai2, df_sleep]
            datasets.append(dfs6)

    for version in dataset_versions:        # Take each dataset to create from the list passed before
        df_merged = functools.reduce(lambda left, right: pd.merge(left, right, on=['user']), datasets[version - 1])
        del df_merged["day_x"]
        del df_merged["day_y"]
        df_merged = df_merged.round(2).set_index("user")
        if use_processed_data:
            print("Creating train_set_v{}_clean.csv".format(version))
            if version == 5 or version == 6:
                # Users with missing FEATURES are removed; print which ones and in which columns, so that it can be checked.
                # A missing questionnaire score (e.g. STAI2) does not remove the user here: each questionnaire
                # keeps all the users that have a score for it (see create_dataset_variants.py and 3_Test_models.py)
                feature_columns = [c for c in df_merged.columns if c != "STAI2"]
                missing = df_merged[df_merged[feature_columns].isna().any(axis=1)]
                for user, row in missing.iterrows():
                    print("  {} removed from train_set_v{}_clean: missing values in {}".format(user, version, list(row[feature_columns][row[feature_columns].isna()].index)))
                df_merged2 = df_merged.dropna(subset=feature_columns)
                # Users excluded for data quality (decided on the features only, not on the questionnaire scores)
                for user, reason in EXCLUDED_USERS.items():
                    if user in df_merged2.index:
                        print("  {} removed from train_set_v{}_clean: {}".format(user, version, reason))
                        df_merged2 = df_merged2.drop(index=user)
                print("  Users in train_set_v{}_clean: {}".format(version, len(df_merged2)))
                df_merged2.to_csv(os.getcwd() + "/Datasets/train_set_v{}_clean.csv".format(version))
            else:
                df_merged.to_csv(os.getcwd() + "/Datasets/train_set_v{}_clean.csv".format(version))
        else:
            print("Creating train_set_v{}.csv".format(version))
            df_merged.to_csv(os.getcwd() + "/Datasets/train_set_v{}.csv".format(version))

    print("Done!")



if __name__=="__main__":
    path, users = lib.get_path_and_users("RR")  # We only check RR for the case where processed data is not used
    create_dataset(path, users, True, [4])
