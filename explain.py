import pandas as pd


def explain(result, name, row):
    model = result["models"][name]
    original_score = model.predict_proba(row)[0, 1]
    training = result["X_train"]
    rows = []
    for feature in row:
        reference = (
            training[feature].median()
            if pd.api.types.is_numeric_dtype(training[feature])
            else training[feature].mode().iloc[0]
        )
        modified = row.copy()
        modified[feature] = reference
        modified_score = model.predict_proba(modified)[0, 1]
        rows.append(
            {
                "Feature": feature,
                "Change": original_score - modified_score,
                "Reference": str(reference),
            }
        )
    return pd.DataFrame(rows).sort_values("Change", key=abs, ascending=False)
