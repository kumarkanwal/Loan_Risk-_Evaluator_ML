import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
)


def fairness(result, name):
    predictions = result["models"][name].predict_proba(result["X_test"])[:, 1] >= 0.5
    actual = result["y_test"].to_numpy()
    audit = result["audit"]
    rows = []
    groups = (
        {
            "Age band": pd.cut(
                audit.age, [0, 29, 49, 120], labels=["Under 30", "30–49", "50+"]
            )
        }
        if "age" in audit
        else {}
    )
    for label, bands in groups.items():
        for group in bands.dropna().unique():
            mask = (bands == group).to_numpy()
            tn, fp, fn, tp = confusion_matrix(
                actual[mask], predictions[mask], labels=[0, 1]
            ).ravel()
            rows.append(
                {
                    "Attribute": label,
                    "Group": str(group),
                    "N": int(mask.sum()),
                    "FPR": fp / (fp + tn) if fp + tn else np.nan,
                    "FNR": fn / (fn + tp) if fn + tp else np.nan,
                    "Actual bad": int(fn + tp),
                    "Actual good": int(fp + tn),
                }
            )
    return pd.DataFrame(rows)
