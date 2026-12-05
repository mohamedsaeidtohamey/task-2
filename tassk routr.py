import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

sns.set_theme(style="whitegrid")

df = pd.read_csv("healthcare-dataset-stroke-data.csv")

print(df.head())
df.info()
print(df.describe(include="all"))

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="stroke")
plt.title("Stroke Class Distribution")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, col in zip(axes, ["gender", "work_type", "smoking_status"]):
    sns.countplot(data=df, x=col, hue="stroke", ax=ax)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=35)

plt.tight_layout()
plt.show()

df = df[df["gender"] != "Other"].copy()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, col in zip(axes, ["age", "avg_glucose_level", "bmi"]):
    sns.histplot(data=df, x=col, kde=True, ax=ax)
    ax.set_title(col)

plt.tight_layout()
plt.show()

numeric_cols = [
    "age", "avg_glucose_level", "bmi",
    "hypertension", "heart_disease", "stroke"
]

plt.figure(figsize=(9, 6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
plt.show()

print(df.isnull().sum())

df["bmi"] = df["bmi"].fillna(df["bmi"].median())

print(df.isnull().sum())

print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

df = df.drop(columns=["id"])

plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="avg_glucose_level")
plt.show()

df = pd.get_dummies(
    df,
    columns=[
        "gender",
        "work_type",
        "smoking_status",
        "ever_married",
        "Residence_type"
    ],
    drop_first=True,
    dtype=int
)

df = df.reset_index(drop=True)

X = df.drop(columns=["stroke"])
y = df["stroke"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

numeric_features = ["age", "avg_glucose_level", "bmi"]

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[numeric_features] = scaler.fit_transform(
    X_train[numeric_features]
)

X_test[numeric_features] = scaler.transform(
    X_test[numeric_features]
)

print(y_train.value_counts())

smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print(y_train_balanced.value_counts())

print(X_train_balanced.shape)
print(y_train_balanced.shape)

high_risk_persona = {
    "Age": "Older adult",
    "Health factors": "Hypertension or heart disease",
    "Glucose": "Elevated average glucose level",
    "BMI": "BMI requiring clinical assessment",
    "Smoking": "Current or previous smoking"
}

for key, value in high_risk_persona.items():
    print(key, ":", value)

print("Data preprocessing completed successfully.")
