import plotly.express as px
import streamlit as st


def show_dashboard(target, results):
    st.title("Loan Default Risk Prediction and Explainability")
    good_count = int((target == 0).sum())
    bad_count = int((target == 1).sum())

    records, good, bad, models = st.columns(4)
    records.metric("Records", len(target))
    good.metric("Good credit", good_count)
    bad.metric("Bad credit", bad_count)
    models.metric("Models", len(results["models"]))

    chart, summary = st.columns(2)
    distribution = px.pie(
        names=["Good", "Bad"],
        values=[good_count, bad_count],
        hole=0.5,
        title="Credit risk distribution",
    )
    chart.plotly_chart(distribution, use_container_width=True)
    summary.subheader("Selected by training CV")
    summary.write(results["best"])
    summary.dataframe(results["metrics"].round(3), hide_index=True)



def show_about():

    st.title("About Project", anchor=False)

    st.subheader("Project Overview", anchor=False)

    st.write("""
    Loan Default Risk Prediction and Explainability is a machine
    learning project that analyses historical financial data to
    estimate the credit risk of loan applicants. The system also
    examines model performance, prediction explanations and fairness.
    """)

    st.subheader("Project Objectives", anchor=False)

    st.markdown("""
    - Predict whether an applicant belongs to a high-risk category.
    - Compare different machine learning algorithms.
    - Identify factors influencing predictions.
    - Evaluate model fairness across age groups.
    - Understand the limitations of credit risk prediction.
    """)

    st.subheader("Dataset", anchor=False)

    st.write("""
    The German Credit dataset contains 1,000 records and 20 input
    features. It includes 700 good-credit and 300 bad-credit records.
    Seventeen features are used for model training after excluding
    age, personal status and foreign worker status.
    """)

    st.markdown("""
    **Dataset Source:**
    [UCI German Credit Dataset](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
    | [OpenML](https://www.openml.org/d/31)
    """)

    st.subheader("Machine Learning Models", anchor=False)

    st.markdown("""
    - Baseline Classifier
    - Logistic Regression
    - Decision Tree
    - Random Forest
    """)

    st.subheader("Methodology", anchor=False)

    st.write("""
    The dataset is divided into 75% training and 25% testing data.
    Five-fold stratified cross-validation is used to select the model.
    Performance is evaluated using accuracy, precision, recall,
    F1-score, ROC-AUC and Brier score.
    """)

    st.subheader("Explainability and Fairness", anchor=False)

    st.write("""
    Permutation importance identifies influential features, while
    individual prediction analysis explains changes in risk scores.
    Fairness is examined by comparing false positive and false
    negative rates across different age groups.
    """)

    st.subheader("Technologies Used", anchor=False)

    st.markdown("""
    - Python
    - Streamlit
    - Pandas and NumPy
    - Scikit-learn
    - Plotly
    """)

    st.subheader("Limitations", anchor=False)

    st.markdown("""
    - Limited dataset size and historical financial information.
    - Unequal distribution of good and bad credit records.
    - Limited fairness analysis across demographic groups.
    - Predicted risk scores may not be perfectly calibrated.
    - The dataset represents credit risk classifications rather
      than confirmed loan defaults.
    """)

    st.subheader("Group Members", anchor=False)

    st.markdown("""
    1. Kanwal Kumar
    2. Chandni Bai
    3. Sonu Lohana
    4. Malik Abdullah Naeem
    """)



