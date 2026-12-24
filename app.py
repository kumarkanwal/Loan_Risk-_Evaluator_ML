import streamlit as st

from analysis import show_dataset, show_explainability
from dashboard import show_about, show_dashboard
from data import load_data
from models import train
from performance import show_performance
from prediction import show_prediction

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "Baseline"]
PAGES = [
    "Dashboard",
    "Risk Prediction",
    "Dataset Analysis",
    "Model Performance",
    "Explainability & Fairness",
    "About Project",
]


# Data and training are cached separately for real and synthetic records.
@st.cache_data
def get_dataset():
    return load_data()


@st.cache_resource
def get_results():
    features, target = get_dataset()
    return train(features, target)


def main():
    st.set_page_config(page_title="Loan Risk AI", page_icon="🏦", layout="wide")
    st.sidebar.title("Loan Risk AI")
    page = st.sidebar.radio("Navigation", PAGES)

    try:
        features, target = get_dataset()
        results = get_results()

    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Unable to load dataset or train models: {error}")
        return



    model_name = st.sidebar.selectbox(
        "Model", MODEL_NAMES, index=MODEL_NAMES.index(results["best"])
    )

    # Group Members
    st.sidebar.divider()
    st.sidebar.subheader("Group Members")
    st.sidebar.write("1. Kanwal Kumar")
    st.sidebar.write("2. Chandni bai")
    st.sidebar.write("3. Sonu Lohana")
    st.sidebar.write("4. Malik Abdullah Naeem")

    if page == "Dashboard":
        show_dashboard(target, results)
    elif page == "Risk Prediction":
        show_prediction(results, model_name)
    elif page == "Dataset Analysis":
        show_dataset(features, target)
    elif page == "Model Performance":
        show_performance(results, model_name)
    elif page == "Explainability & Fairness":
        show_explainability(results, model_name)
    elif page == "About Project":
        show_about()


if __name__ == "__main__":
    main()
