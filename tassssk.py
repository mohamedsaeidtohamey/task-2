import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("diabetes.csv")

print("Dataset Information:")
df.info()

print("\nDataset Description:")
print(df.describe())

print("\nFirst 5 Rows:")
print(df.head())

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Outcome")
plt.title("Diabetes Outcome Distribution")
plt.show()

plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

print("\nMissing Values:")
print(df.isnull().sum())

invalid_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nInvalid Zero Values:")
for col in invalid_columns:
    print(col, (df[col] == 0).sum())

df[invalid_columns] = df[invalid_columns].replace(0, np.nan)

imputer = SimpleImputer(strategy="median")
df[invalid_columns] = imputer.fit_transform(df[invalid_columns])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

kernels = ["linear", "rbf", "poly"]
results = {}

for kernel in kernels:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel=kernel, random_state=42))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    results[kernel] = accuracy

    print("\nKernel:", kernel)
    print("Accuracy:", accuracy)
    print(classification_report(y_test, y_pred, zero_division=0))

print("\nKernel Comparison:")
for kernel, accuracy in results.items():
    print(kernel, ":", accuracy)

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

param_grid = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", "auto", 0.01, 0.1, 1],
    "svm__kernel": ["linear", "rbf", "poly"]
}

grid_search = GridSearchCV(
    svm_pipeline,
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest CV Accuracy:")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_
best_pred = best_model.predict(X_test)

print("\nBest Model Accuracy:")
print(accuracy_score(y_test, best_pred))

print("\nBest Model Classification Report:")
print(classification_report(y_test, best_pred, zero_division=0))

best_svm = best_model.named_steps["svm"]

support_vectors = best_svm.n_support_.sum()
support_ratio = support_vectors / len(X_train)

print("\nSupport Vectors Per Class:")
print(best_svm.n_support_)

print("Total Support Vectors:", support_vectors)
print("Support Vector Ratio:", support_ratio)

rng = np.random.default_rng(42)

X_train_noisy = X_train.copy()
X_test_noisy = X_test.copy()

noise_std = X_train["Glucose"].std() * 0.10

X_train_noisy["Glucose"] += rng.normal(
    0, noise_std, len(X_train_noisy)
)

X_test_noisy["Glucose"] += rng.normal(
    0, noise_std, len(X_test_noisy)
)

noisy_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(**best_svm.get_params()))
])

noisy_model.fit(X_train_noisy, y_train)

noisy_pred = noisy_model.predict(X_test_noisy)

print("\nRobustness Test:")
print("Noisy Accuracy:", accuracy_score(y_test, noisy_pred))

print(classification_report(
    y_test, noisy_pred, zero_division=0
))

bonus_models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=42))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

print("\nBonus Models Comparison:")

for name, model in bonus_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\nModel:", name)
    print("Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))
