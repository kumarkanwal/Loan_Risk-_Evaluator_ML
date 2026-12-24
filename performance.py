import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def show_performance(results, model_name):
    st.title("Model performance")
    st.write(
        "Stratified 75/25 split. Five-fold training CV selects the model. "
        "Held-out metrics are descriptive."
    )
    st.dataframe(results["metrics"].round(3), hide_index=True)

    roc = go.Figure()
    for name, (false_positive_rate, true_positive_rate) in results["curves"].items():
        roc.add_scatter(x=false_positive_rate, y=true_positive_rate, name=name)
    roc.update_layout(
        title="ROC curves",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
    )
    st.plotly_chart(roc, use_container_width=True)

    matrix = px.imshow(
        results["matrices"][model_name],
        text_auto=True,
        x=["Pred good", "Pred bad"],
        y=["Actual good", "Actual bad"],
        title="Confusion matrix",
    )
    st.plotly_chart(matrix, use_container_width=True)

    observed, predicted = results["calibration"][model_name]
    calibration = go.Figure()
    calibration.add_scatter(x=predicted, y=observed, name=model_name)
    calibration.add_scatter(x=[0, 1], y=[0, 1], name="Ideal")
    calibration.update_layout(
        title="Calibration diagnostic",
        xaxis_title="Mean predicted score",
        yaxis_title="Observed bad-credit rate",
    )
    st.plotly_chart(calibration, use_container_width=True)
    st.write(
        "False negatives miss bad-credit cases. False positives flag good-credit cases. "
        "A lower Brier score is better."
    )
