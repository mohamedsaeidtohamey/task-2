
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load Datasets
student_df = pd.read_csv("Expanded_data_with_more_features.csv")
house_df = pd.read_csv("house_data.csv")


def regression_model(df, target, title, drop_cols=None):

    print("\n", "=" * 50)
    print(title)
    print("=" * 50)

    # 1. Dataset Exploration
    print("\nDataset Shape:", df.shape)
    print("\nFirst 5 Rows:")
    print(df.head())
    print("\nDataset Information:")
    print(df.info())
    print("\nStatistical Summary:")
    print(df.describe(include="all"))

    print("\nMissing Values:")
    print(df.isnull().sum())

    # 2. Data Preprocessing
    df = df.copy()

    if drop_cols:
        df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # Convert date into useful numerical features
    if "date" in df.columns:
        date = pd.to_datetime(
            df["date"], format="%Y%m%dT%H%M%S", errors="coerce"
        )
        df["year"] = date.dt.year
        df["month"] = date.dt.month
        df.drop(columns=["date"], inplace=True)

    # Treat zipcode as categorical
    if "zipcode" in df.columns:
        df["zipcode"] = df["zipcode"].astype(str)

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Remove rows with missing target
    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    # 3. Exploratory Data Analysis
    plt.figure(figsize=(8, 5))
    sns.histplot(y, kde=True)
    plt.title("Target Variable Distribution")
    plt.xlabel(target)
    plt.show()

    numeric_df = df.select_dtypes(include=np.number)

    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Matrix")
    plt.show()

    # Outlier Detection using IQR
    numeric_features = X.select_dtypes(include=np.number)

    for col in numeric_features.columns:
        Q1 = numeric_features[col].quantile(0.25)
        Q3 = numeric_features[col].quantile(0.75)
        IQR = Q3 - Q1

        outliers = (
            (numeric_features[col] < Q1 - 1.5 * IQR) |
            (numeric_features[col] > Q3 + 1.5 * IQR)
        ).sum()

        if outliers > 0:
            print(f"{col}: {outliers} potential outliers")

    print("Outliers are inspected and retained to avoid removing valid observations.")

    # 4. Feature Scaling and Encoding
    numeric_features = X.select_dtypes(include=np.number).columns
    categorical_features = X.select_dtypes(exclude=np.number).columns

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    # 5. Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nTraining Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    # 6. Linear Regression Model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression())
    ])

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # 7. Model Evaluation
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation:")
    print("Mean Squared Error:", mse)
    print("Root Mean Squared Error:", rmse)
    print("Mean Absolute Error:", mae)
    print("R-Squared:", r2)

    # 8. Visualization
    plt.figure(figsize=(8, 6))

    sns.scatterplot(x=y_test, y=y_pred, alpha=0.5)

    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--"
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted Values")
    plt.show()

    # Display Results
    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    print("\nPrediction Results:")
    print(results.head(10))

    # 9. Conclusion
    print("\nConclusion:")
    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    return model


# MAIN ASSIGNMENT
student_model = regression_model(
    student_df,
    target="MathScore",
    title="Student Performance Regression",
    drop_cols=["Unnamed: 0"]
)


# BONUS ASSIGNMENT
house_model = regression_model(
    house_df,
    target="price",
    title="House Price Regression",
    drop_cols=["id"]
)
