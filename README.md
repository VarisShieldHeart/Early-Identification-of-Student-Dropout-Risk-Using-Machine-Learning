# Early Identification of Student Dropout Risk Using Machine Learning

A machine learning project for the early identification of university students at risk of dropping out using academic, demographic, and socioeconomic data.


## Project overview

Student dropout is a significantly important because it impacts on both institutions and students in higher graduation. Early identification of students dropout help institutions to provide help and consultment for students at risk, and improve graduation rate. 

This project developes, tunes and evaluate multiple supervised machine learning models inorder to predict if a student is at risk of dropout.

The complete machine learning pipeline includes data preprocessing, feature selection, model training, hyperparameter tuning, model comparison, and final evaluation.


## Objectives

- Predict whether a student will graduate or drop out.
- Build a complete machine learning pipeline.
- Compare multiple supervised learning algorithms.
- Optimize model hyperparameters.
- Select the best-performing model using validation data.
- Evaluate the selected model on unseen test data.


## Dataset

Source: UCI Machine Learning Repository

Dataset:
Predict Students' Dropout and Academic Success

The dataset contains information about 4,424 university students, including:

- Demographic information
- Academic performance
- Socioeconomic indicators
- Enrollment information
- ...

Link:
https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success


## Project Workflow

1. Load the dataset.
2. Remove unnecessary features.
3. Convert the target variable into binary classes.
4. Split the dataset into training, validation, and test sets.
5. Standardize numerical features.
6. Balance the training data using RandomOverSampler.
7. Train multiple machine learning models.
8. Perform hyperparameter tuning using GridSearchCV.
9. Select the best model based on validation F1-score.
10. Evaluate the selected model on the test dataset.


## Data Preprocessing

The preprocessing pipeline includes:

- Removing irrelevant features
- Binary target encoding
- Train/Validation/Test split
- Feature scaling using StandardScaler
- Class balancing using RandomOverSampler

The original dataset contains three target classes:

- Graduate
- Dropout
- Enrolled

For this project, the "Enrolled" class was excluded to formulate a binary classification problem.

Inorder to avoid data leakage:

- The scaler is fitted only on the training data.
- Oversampling is applied only to the training data.


## Feature Selection

The following features were removed after analysis because they contributed little to model performance:

- Educational special needs
- International
- Daytime/Evening attendance
- Gender
- Mother's qualification
- Father's qualification
- Mother's occupation
- Father's occupation

After evaluating the models' performance, comparing each feature's contribution, and analyzing feature distributions against the target variable, these features were found to contribute little to the prediction task. Removing them simplified the models while maintaining, and in some cases improving, predictive performance.


## Models

Model                        |  HyperParameterTuning
-----------------------------|----------------------
K-Nearest Neighbors          |  GridSearchCV
Ridge Classifier             |  GridSearchCV
Support Vector Classifier    |  GridSearchCV
Neural Network               |  EarlyStopping


## Hyperparameter Tuning

GridSearchCV with five-fold cross-validation was used to optimize the hyperparameters of the scikit-learn models.

The neural network uses:

- Adam optimizer
- EarlyStopping
- Validation monitoring


## Model Selection

The validation dataset was used to compare all trained models.

Evaluation metrics:

- F1-score
- Recall
- Accuracy

The model with the highest validation F1-score was selected for final evaluation.

The test dataset was used only once after model selection.


## Result

Model                     |  Accuracy   |   F1      |   Recall
--------------------------|-------------|-----------|---------
K-Nearest Neighbors       |  0.888      |   0.843   |   0.768
Ridge Classifier          |  0.915      |   0.889   |   0.877
Support Vector Classifier |  0.912      |   0.885   |   0.866
Neural Network            |  0.916      |   0.890   |   0.870

The Neural Network achieved the highest validation F1-score and was therefore selected as the final model for testing.


## Visualizations

### Confusion Matrix

Shows the classification performance of the selected model on the test set.

![Confusion Matrix](Documentations/ConfusionMatrix.png)

### Top 10 Feature Importance

Illustrates the most influential features for predicting student dropout.

![Top 10 Feature Importance](Documentations/Top10FeatureImportance.png)


## Project Structure

```text
Early Identification of Student Dropout Risk Using Machine Learning/
│
├── Data set/
│   └── data.csv
│
├── Documentations/
│   ├── ConfusionMatrix.png
│   └── Top10FeatureImportance.png
│
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── main.py
│
├── README.md
├── requirements.txt
└── LICENSE
```


## Installation

```bash
git clone https://github.com/VarisShieldHeart/Early-Identification-of-Student-Dropout-Risk-Using-Machine-Learning.git
```

Move into the project directory

```bash
cd Early-Identification-of-Student-Dropout-Risk-Using-Machine-Learning
```

Install the required packages

```bash
pip install -r requirements.txt
```


## Running The Program

Use:
```bash
python main.py
```

The program will:

1. Load and preprocess the dataset.
2. Split the data into training, validation, and test sets.
3. Standardize the features and balance the training data.
4. Train all machine learning models.
5. Select the best model based on the validation F1-score.
6. Evaluate the selected model on the test dataset.
7. Display the final classification report.


## Technologies Used

### Programming Language

- Python

### Machine Learning

- Scikit-learn
- TensorFlow / Keras

### Data Processing

- Pandas
- NumPy

### Visualization

- Matplotlib

### Handling Imbalanced Data

- imbalanced-learn


## Future Improvements

- Save trained models using Joblib and TensorFlow.
- Create a prediction interface for new student data.
- Add SHAP model explainability.
- Track experiments with MLflow.


## Design Decisions

Several important decisions were made during development:

- Converted the original three-class problem (Dropout, Graduate, Enrolled) into a binary classification task by excluding the "Enrolled" class, as these students had not yet reached a final outcome.
- Selected the best model using the validation set rather than the test set to avoid information leakage.
- Applied oversampling only to the training data to prevent biased evaluation.
- Used the F1-score as the primary model selection metric because correctly identifying students at risk of dropping out was more important than maximizing overall accuracy.
- Removed low-impact features after feature analysis to simplify the model while maintaining predictive performance.


## Author

**Yusof Sisakht**

GitHub: https://github.com/VarisShieldHeart