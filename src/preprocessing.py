from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def data_processing():
    PATH = Path("Data set/data.csv")
    cols = [
        "martial status",
        "application mode",
        "application order",
        "course",
        "daytime/evening attendance",
        "previous qualification",
        "previouse qualification(grade)",
        "nationality",
        "mq",
        "fq",
        "mo",
        "fo",
        "admission grade",
        "displaced",
        "educational special needs",
        "debtor",
        "tuition fees up to date",
        "gender",
        "scholarship holder",
        "age at enrollment",
        "international",
        "CU 1st sem(cred)",
        "CU 1st sem(enr)",
        "CU 1st sem(eval)",
        "CU 1st sem(app)",
        "CU 1st sem(grade)",
        "CU 1st sem(NoEval)",
        "CU 2nd sem(cred)",
        "CU 2nd sem(enr)",
        "CU 2nd sem(eval)",
        "CU 2nd sem(app)",
        "CU 2nd sem(grade)",
        "CU 2nd sem(NoEval)",
        "ur",
        "ir",
        "GDP",
        "Target",
    ]
    data = pd.read_csv(PATH, sep=";")
    data.columns = cols
    data = data.drop(
        [
            "educational special needs",
            "international",
            "daytime/evening attendance",
            "gender",
            "mq",
            "fq",
            "mo",
            "fo",
        ],
        axis=1,
    )

    data = data[data["Target"].isin(["Dropout", "Graduate"])]
    target_mapping = {"Dropout": 1, "Graduate": 0}
    data["Target"] = data["Target"].map(target_mapping)

    return data


def feature_and_target(data):
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    return X, y


def fit_scaler(x_train_data):
    scaler = StandardScaler()
    return scaler.fit(x_train_data)


def X_Y_processing(x_data, y_data, scaler_fitted, ros=False):
    x_data = scaler_fitted.transform(x_data)

    if ros:
        random_over_sampler = RandomOverSampler(
            sampling_strategy="auto", random_state=32
        )
        x_data, y_data = random_over_sampler.fit_resample(x_data, y_data)

    return x_data, y_data


def train_test_valid(data):
    X, y = feature_and_target(data)

    x_train, x_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42
    )
    x_test, x_valid, y_test, y_valid = train_test_split(
        x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    return x_train, y_train, x_test, y_test, x_valid, y_valid
