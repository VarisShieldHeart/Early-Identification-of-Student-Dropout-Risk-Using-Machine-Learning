import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    classification_report,
)


def NN_result_classification(pred):
    return (pred > 0.5).astype(int)


def compute_recall(y_valid, valid_pred):
    recall = recall_score(y_valid, valid_pred)

    return recall


def compute_accuracy(y_valid, valid_pred):
    accuracy = accuracy_score(y_valid, valid_pred)

    return accuracy


def compute_f1(y_valid, valid_pred):
    f1 = f1_score(y_valid, valid_pred)

    return f1


def generate_classification(y_valid, valid_pred):
    classification = classification_report(y_valid, valid_pred)

    return classification


def eval_models(x_valid, y_valid, models):
    eval_data = []

    for name, model in models.items():
        pred = model.predict(x_valid)
        if name == "NN":
            pred = NN_result_classification(pred)

        eval_data.append(
            {
                "model": name,
                "estimator": model,
                "recall": compute_recall(y_valid, pred),
                "f1": compute_f1(y_valid, pred),
                "accuracy": compute_accuracy(y_valid, pred),
            }
        )
    eval_data = pd.DataFrame(eval_data)

    best_model = eval_data.sort_values("f1", ascending=False).iloc[0]

    return best_model["estimator"], best_model["model"]


def best_model_evaluation(x_test, y_test, best_model, is_NN=False):
    test_pred = best_model.predict(x_test)
    if is_NN:
        test_pred = NN_result_classification(test_pred)

    classification_report_result = generate_classification(y_test, test_pred)

    return classification_report_result
