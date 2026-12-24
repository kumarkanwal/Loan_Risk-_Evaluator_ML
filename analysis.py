import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.inspection import permutation_importance

from fairness import fairness


def show_dataset(features, target):
    st.title("Dataset analysis")
    st.dataframe(features.head(30))
    summary = pd.DataFrame(
        {
            "dtype": features.dtypes.astype(str),
            "missing": features.isna().sum(),
            "unique": features.nunique(),
        }
    )
    st.dataframe(summary)
    st.write("Duplicate rows:", int(features.duplicated().sum()))
    st.write(
        "Excluded from prediction: age, personal_status, foreign_worker "
        "(where present). Target is separate."
    )

    feature = st.selectbox("Explore feature", features.columns)
    labelled_data = features.assign(Risk=target.map({0: "Good", 1: "Bad"}))
    histogram = px.histogram(labelled_data, x=feature, color="Risk", barmode="group")
    st.plotly_chart(histogram, use_container_width=True)


def show_explainability(results, model_name):
    st.title("Explainability and fairness")
    test_features = results["X_test"]
    importance = permutation_importance(
        results["models"][model_name],
        test_features,
        results["y_test"],
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
    )
    ranking = pd.DataFrame(
        {
            "Feature": test_features.columns,
            "Importance": importance.importances_mean,
        }
    ).sort_values("Importance", ascending=False)
    chart = px.bar(
        ranking,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Held-out permutation importance",
    )
    st.plotly_chart(chart, use_container_width=True)

    group_rates = fairness(results, model_name)
    st.dataframe(group_rates, hide_index=True)
    if not group_rates.empty:
        errors = px.bar(
            group_rates,
            x="Group",
            y=["FPR", "FNR"],
            barmode="group",
            title="Age-group error rates",
        )
        st.plotly_chart(errors, use_container_width=True)

    st.warning(
        "Small groups produce uncertain rates. Missing denominators are undefined. "
        "Excluding sensitive fields does not establish fairness. Historical data "
        "and proxy features may encode bias. No protected traits are inferred."
    )
