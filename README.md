# Project 2 – Data Classification Using AI

## Introduction

This project demonstrates a basic machine learning classification system using the Iris Dataset. Unlike Project 1, where responses were manually defined using rules, this project allows the computer to learn patterns from historical data and make predictions on unseen data.

The workflow consists of:

1. Loading a dataset
2. Splitting data into training and testing sets
3. Scaling features
4. Training a K-Nearest Neighbors (KNN) model
5. Making predictions
6. Evaluating model performance

This project introduces the fundamentals of supervised learning and model training.

---

# 1. Import Statements

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score
```

## What are Imports?

Imports allow us to use tools and functions that already exist inside Python libraries.

### Why are they used?

Each import serves a specific purpose:

| Import                | Purpose                                    |
| --------------------- | ------------------------------------------ |
| load_iris             | Loads the Iris dataset                     |
| train_test_split      | Splits data into training and testing sets |
| StandardScaler        | Scales numerical values                    |
| KNeighborsClassifier  | Creates the KNN model                      |
| confusion_matrix      | Evaluates predictions                      |
| classification_report | Shows model performance metrics            |
| f1_score              | Calculates F1 Score                        |

---

# 2. Loading the Dataset

```python
iris = load_iris()
```

## What does it do?

Loads the Iris dataset provided by Scikit-Learn.

The dataset contains:

* 150 flower samples
* 3 flower species
* 4 features per flower

Features:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

Target Classes:

* Setosa
* Versicolor
* Virginica

### Why is it used?

The model needs historical data so it can learn patterns before making predictions.

---

# 3. Features and Target Variables

```python
X = iris.data
y = iris.target
```

## What are Features?

Features are the input values used for learning.

Example:

```text
Sepal Length
Sepal Width
Petal Length
Petal Width
```

These are stored in:

```python
X
```

---

## What is the Target?

The target is the correct answer the model should learn.

Stored in:

```python
y
```

Example:

```text
0 = Setosa
1 = Versicolor
2 = Virginica
```

---

# 4. Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

## What does it do?

Splits the dataset into two parts.

### Training Data

Used to teach the model.

```python
X_train
y_train
```

### Testing Data

Used to check whether the model learned correctly.

```python
X_test
y_test
```

---

### Meaning of `test_size=0.2`

```python
test_size = 0.2
```

20% of data becomes testing data.

80% becomes training data.

For 150 records:

```text
120 Training Samples
30 Testing Samples
```

### Why is it used?

A model should be tested on unseen data to measure real performance.

---

# 5. Feature Scaling

```python
scaler = StandardScaler()
```

## What is Scaling?

Scaling converts features into a common range.

Example:

Without scaling:

```text
Feature A = 1000
Feature B = 1
```

The larger feature dominates calculations.

After scaling:

```text
Feature A ≈ 0
Feature B ≈ 0
```

Both features contribute equally.

---

### Training Scaling

```python
X_train = scaler.fit_transform(X_train)
```

### Testing Scaling

```python
X_test = scaler.transform(X_test)
```

### Why is it used?

KNN relies on distance calculations.

Scaling prevents large values from unfairly influencing predictions.

---

# 6. Creating the KNN Model

```python
model = KNeighborsClassifier(n_neighbors=5)
```

## What is KNN?

KNN stands for:

```text
K-Nearest Neighbors
```

The algorithm classifies a new sample by looking at its nearest neighbors.

---

### Meaning of `n_neighbors=5`

```python
n_neighbors = 5
```

The model looks at the 5 nearest data points.

The majority class among those neighbors becomes the prediction.

Example:

```text
Neighbor 1 = Setosa
Neighbor 2 = Setosa
Neighbor 3 = Setosa
Neighbor 4 = Virginica
Neighbor 5 = Setosa
```

Prediction:

```text
Setosa
```

because it appears most frequently.

---

# 7. Training the Model

```python
model.fit(X_train, y_train)
```

## What does `fit()` do?

The model learns patterns from the training data.

```python
Input Features → X_train
Correct Answers → y_train
```

### Why is it used?

Without training, the model cannot make predictions.

---

# 8. Making Predictions

```python
predictions = model.predict(X_test)
```

## What does `predict()` do?

The model examines unseen data and predicts the flower category.

Example:

```text
Input Flower Features
↓
Model Analysis
↓
Predicted Species
```

---

# 9. Confusion Matrix

```python
confusion_matrix(y_test, predictions)
```

## What is a Confusion Matrix?

A confusion matrix compares:

```text
Actual Values
vs
Predicted Values
```

It helps identify where the model made mistakes.

### Why is it used?

Accuracy alone may hide errors.

The confusion matrix provides detailed insight into prediction quality.

---

# 10. Classification Report

```python
classification_report(y_test, predictions)
```

## What does it show?

The report includes:

* Precision
* Recall
* F1 Score
* Support

### Precision

Measures correctness of positive predictions.

### Recall

Measures how many actual cases were found.

### F1 Score

Balances Precision and Recall.

---

# 11. F1 Score

```python
f1_score(y_test, predictions, average='weighted')
```

## What is F1 Score?

F1 Score combines:

```text
Precision
Recall
```

into a single performance metric.

### Why is it important?

A high F1 Score indicates the model is both accurate and reliable.

---

# Overall Workflow

```text
Load Dataset
↓
Separate Features and Targets
↓
Split Data
↓
Scale Features
↓
Create KNN Model
↓
Train Model
↓
Make Predictions
↓
Evaluate Results
↓
Display Metrics
```

---

# Conclusion

This project introduces supervised machine learning through classification. Using the Iris Dataset, Feature Scaling, Train-Test Split, and the K-Nearest Neighbors algorithm, the model learns patterns from historical data and predicts the species of unseen flowers. The Confusion Matrix and F1 Score provide a reliable way to evaluate model performance and understand prediction quality.
