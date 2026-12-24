import pandas as pd
import plotly.express as px
import streamlit as st

from explain import explain


def applicant_field(column):
    """Use the same training medians and modes as the explanation reference."""
    values = column.dropna()
    label = column.name.replace("_", " ").title()
    if pd.api.types.is_numeric_dtype(values):
        return st.number_input(
            label,
            min_value=float(values.min()),
            max_value=float(values.max()),
            value=float(values.median()),
        )

    options = sorted(values.unique().tolist())
    default = values.mode().iloc[0]
    return st.selectbox(label, options, index=options.index(default))


def show_prediction(results, model_name):
    st.title("Risk prediction")
    st.write(
        "Enter a applicant profile. Defaults are training medians or modes."
    )

    training_data = results["X_train"]
    inputs = {}
    with st.form("applicant"):
        columns = st.columns(3)
        for index, feature in enumerate(training_data):
            with columns[index % len(columns)]:
                inputs[feature] = applicant_field(training_data[feature])
        submitted = st.form_submit_button("Predict risk", type="primary")

    if not submitted:
        return

    applicant = pd.DataFrame([inputs])
    model = results["models"][model_name]
    score = float(model.predict_proba(applicant)[0, 1])
    st.metric("Estimated bad-credit score", f"{score:.1%}")
    st.progress(score)
    st.write(
        "At or above illustrative threshold"
        if score >= 0.5
        else "Below illustrative threshold"
    )
    st.caption(
        "Scores are not guaranteed calibrated probabilities. Threshold 0.5 is illustrative."
    )

    explanation = explain(results, model_name, applicant)
    chart = px.bar(
        explanation.head(10),
        x="Change",
        y="Feature",
        orientation="h",
        color="Change",
        color_continuous_scale="RdBu_r",
        title="Local sensitivity: score minus score at reference",
    )
    st.plotly_chart(chart, use_container_width=True)
    st.dataframe(explanation, hide_index=True)
    st.caption("One-feature-at-a-time changes are not SHAP, additive or causal.")
