import preprocessing
import evaluation
import training
import pandas as pd


def main():
    x_train, y_train, x_valid, y_valid, x_test, y_test = data_retrieving()
    models = models_training(x_train, y_train, x_valid, y_valid)
    best_model, model_name = evaluation.eval_models(x_valid, y_valid, models)

    if model_name == "NN":
        is_NN = True
    best_model_classification = evaluation.best_model_evaluation(
        x_test, y_test, best_model, is_NN
    )

    return best_model_classification


def data_retrieving():
    data = preprocessing.data_processing()

    x_train, y_train, x_test, y_test, x_valid, y_valid = preprocessing.train_test_valid(
        data
    )

    scaler = preprocessing.fit_scaler(x_train)

    x_train, y_train = preprocessing.X_Y_processing(x_train, y_train, scaler, ros=True)
    x_valid, y_valid = preprocessing.X_Y_processing(x_valid, y_valid, scaler, ros=False)
    x_test, y_test = preprocessing.X_Y_processing(x_test, y_test, scaler, ros=False)

    return x_train, y_train, x_valid, y_valid, x_test, y_test


def models_training(x_train, y_train, x_valid, y_valid):
    model_KNN = training.train_KNN(x_train, y_train)
    model_Ridge = training.train_Ridge(x_train, y_train)
    model_SVC = training.train_SVC(x_train, y_train)
    model_NN = training.train_NN(x_train, y_train, x_valid, y_valid)

    return {"KNN": model_KNN, "Ridge": model_Ridge, "SVC": model_SVC, "NN": model_NN}


if __name__ == "__main__":
    classification_result = main()

    print(
        "------------------------- Student Dropout Prediction Project -------------------------",
        "         This project focuses on the early identification of student dropout.         ",
        "The dataset used in this project was obtained from the UCI Machine Learning Repository.",
        "       Additional information and references are available in the README.md file.      ",
        "---------------------------------------------------------------------------------------",
        "",
        sep="\n",
    )

    print(
        "The following results were obtained using a dataset of 4,424 students.",
        "",
        "Classification Report:",
        classification_result,
        sep="\n",
    )
