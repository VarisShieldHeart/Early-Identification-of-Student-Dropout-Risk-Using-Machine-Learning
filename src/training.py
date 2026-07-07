import random

import tensorflow as tf

from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import SVC

SEED = 42
random.seed(SEED)
tf.random.set_seed(SEED)


def train_KNN(x_train, y_train):
    params_KNN = {
        "n_neighbors": [2, 5, 10, 20, 30, 40, 50],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    }
    grid_search_KNN = GridSearchCV(
        KNeighborsClassifier(), param_grid=params_KNN, cv=5, scoring="f1", n_jobs=-1
    )

    grid_search_KNN.fit(x_train, y_train)
    model_KNN = grid_search_KNN.best_estimator_

    return model_KNN


def train_Ridge(x_train, y_train):
    params_ridge = {
        "alpha": [1.0, 2.0, 3.0, 4.0, 5.0],
    }
    grid_search_ridge = GridSearchCV(
        RidgeClassifier(), param_grid=params_ridge, cv=5, scoring="f1", n_jobs=-1
    )

    grid_search_ridge.fit(x_train, y_train)
    model_Ridge = grid_search_ridge.best_estimator_

    return model_Ridge


def train_SVC(x_train, y_train):
    params_SVC = [
        {"kernel": ["linear"], "C": [0.1, 1, 10, 100]},
        {
            "kernel": ["rbf"],
            "C": [0.1, 1, 10, 100],
            "gamma": ["scale", "auto", 0.01, 0.1],
        },
        {
            "kernel": ["poly"],
            "C": [0.1, 1, 10],
            "degree": [2, 3, 4],
            "gamma": ["scale", "auto"],
        },
    ]
    grid_search_SVC = GridSearchCV(
        SVC(), param_grid=params_SVC, cv=5, scoring="f1", n_jobs=-1
    )

    grid_search_SVC.fit(x_train, y_train)
    model_SVC = grid_search_SVC.best_estimator_

    return model_SVC


def train_NN(x_train, y_train, x_valid, y_valid):
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    model_NN = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model_NN.compile(
        optimizer=tf.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model_NN.fit(
        x_train,
        y_train,
        epochs=100,
        validation_data=(x_valid, y_valid),
        callbacks=[early_stopping],
    )

    return model_NN
