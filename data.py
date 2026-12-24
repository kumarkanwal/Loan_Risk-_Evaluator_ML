import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DROP = ["personal_status", "foreign_worker", "age"]


def load_data():
    dataset = fetch_openml(data_id=31, as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.astype(str).map({"good": 0, "bad": 1})
    if y.isna().any():
        raise ValueError("Unexpected target labels")
    return (X, y.astype(int))


    score = -2 + X.duration / 50 + X.credit_amount / 15000
    score += 1.1 * (X.credit_history == "poor")
    probability = 1 / (1 + np.exp(-score))
    return (X, pd.Series(rng.binomial(1, probability), name="class"))


def preprocessor(X_train):
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in X_train if column not in numeric]
    numbers = Pipeline(
        [
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categories = Pipeline(
        [
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numbers, numeric),
            ("cat", categories, categorical),
        ]
    )
