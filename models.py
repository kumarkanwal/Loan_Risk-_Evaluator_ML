import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data import DROP, SEED, preprocessor


def train(X, y):
    features = X.drop(columns=DROP, errors="ignore")
    train_idx, test_idx = train_test_split(
        np.arange(len(X)), test_size=0.25, random_state=SEED, stratify=y
    )
    X_train, X_test = (features.iloc[train_idx], features.iloc[test_idx])
    y_train, y_test = (y.iloc[train_idx], y.iloc[test_idx])
    models = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=1,
        ),
    }
    fitted = {}
    rows = []
    curves = {}
    matrices = {}
    calibration = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor(X_train)), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        probabilities = pipe.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        rows.append(
            {
                "Model": name,
                "CV_AUC": scores.mean(),
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1": f1_score(y_test, predictions, zero_division=0),
                "ROC_AUC": roc_auc_score(y_test, probabilities),
                "Brier": brier_score_loss(y_test, probabilities),
            }
        )
        fitted[name] = pipe
        curves[name] = roc_curve(y_test, probabilities)[:2]
        matrices[name] = confusion_matrix(y_test, predictions, labels=[0, 1])
        calibration[name] = calibration_curve(
            y_test, probabilities, n_bins=5, strategy="quantile"
        )
    metrics = pd.DataFrame(rows)
    best = metrics.sort_values("CV_AUC", ascending=False).iloc[0].Model
    return {
        "models": fitted,
        "metrics": metrics,
        "best": best,
        "curves": curves,
        "matrices": matrices,
        "calibration": calibration,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "audit": X.iloc[test_idx],
        "features": features,
    }
