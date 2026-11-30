import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os

st.set_page_config(
    page_title="Banking Fraud Detection",
    page_icon="🔎",
    layout="wide"
)

st.title("Banking Fraud Detection System")
st.caption("CODTECH Data Science Internship | Intern ID: CITS9000")

st.markdown("""
This application demonstrates machine learning-based credit card fraud detection
using a public historical transaction dataset.
""")

MODEL_PATH = "fraud_detection_model.pkl"
SCALER_PATH = "fraud_detection_scaler.pkl"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_dataset():
    return pd.read_csv("creditcard.csv")


if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    st.error(
        "Model files are missing. Upload fraud_detection_model.pkl "
        "and fraud_detection_scaler.pkl to the GitHub repository."
    )
    st.stop()

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    ["Dashboard", "Fraud Prediction", "Model Information"]
)


if page == "Dashboard":
    st.header("Transaction Dashboard")

    if not os.path.exists("creditcard.csv"):
        st.warning(
            "The dataset is not included in this repository to keep it lightweight. "
            "Fraud prediction is available without the dataset."
        )
        st.info(
            "Dataset source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
        )
    else:
        try:
            data = load_dataset()

            total = len(data)
            fraud_count = int((data["Class"] == 1).sum())
            genuine_count = int((data["Class"] == 0).sum())
            fraud_percent = fraud_count / total * 100 if total else 0

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Transactions", f"{total:,}")
            col2.metric("Genuine Transactions", f"{genuine_count:,}")
            col3.metric("Fraudulent Transactions", f"{fraud_count:,}")
            col4.metric("Fraud Rate", f"{fraud_percent:.3f}%")

            st.subheader("Genuine vs Fraudulent Transactions")

            counts = (
                data["Class"]
                .map({0: "Genuine", 1: "Fraud"})
                .value_counts()
                .rename_axis("Transaction Type")
                .reset_index(name="Count")
            )

            fig = px.bar(
                counts,
                x="Transaction Type",
                y="Count",
                color="Transaction Type",
                title="Transaction Class Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Transaction Amount Distribution")

            amount_data = data.copy()
            amount_data["Transaction Type"] = amount_data["Class"].map(
                {0: "Genuine", 1: "Fraud"}
            )

            amount_fig = px.histogram(
                amount_data,
                x="Amount",
                color="Transaction Type",
                nbins=50,
                title="Transaction Amounts"
            )
            st.plotly_chart(amount_fig, use_container_width=True)

            st.subheader("Dataset Preview")
            st.dataframe(data.head(10), use_container_width=True)

        except Exception as e:
            st.error(f"Could not load the dataset: {e}")


elif page == "Fraud Prediction":
    st.header("Predict a Transaction")

    st.info(
        "Enter the transaction features. V1 to V28 are anonymized features "
        "from the original dataset. This is an educational demonstration, "
        "not a live banking security system."
    )

    with st.form("prediction_form"):
        time_value = st.number_input(
            "Time (seconds since the first transaction in the dataset)",
            min_value=0.0,
            value=10000.0
        )

        amount_value = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=100.0
        )

        st.subheader("Anonymized Features")

        features = {}
        cols = st.columns(4)

        for i in range(1, 29):
            with cols[(i - 1) % 4]:
                features[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    format="%.6f"
                )

        submitted = st.form_submit_button("Analyze Transaction")

    if submitted:
        try:
            input_data = {
                "Time": time_value,
                **features,
                "Amount": amount_value
            }

            input_df = pd.DataFrame([input_data])
            input_df = input_df[model.feature_names_in_]

            input_df[["Time", "Amount"]] = scaler.transform(
                input_df[["Time", "Amount"]]
            )

            prediction = int(model.predict(input_df)[0])
            probability = float(model.predict_proba(input_df)[0][1])

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Class",
                "Potential Fraud" if prediction == 1 else "Genuine"
            )

            col2.metric(
                "Estimated Fraud Probability",
                f"{probability:.2%}"
            )

            if prediction == 1:
                st.error(
                    "The model has flagged this transaction as potentially fraudulent."
                )
            else:
                st.success(
                    "The model has classified this transaction as genuine."
                )

            st.caption(
                "The result is a model prediction, not confirmation of fraud. "
                "The probability is not necessarily calibrated."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")


elif page == "Model Information":
    st.header("Model Information")

    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Number of Trees:** 100")
    st.write("**Class Weighting:** balanced_subsample")
    st.write("**Training Dataset:** Public Credit Card Fraud Detection dataset")
    st.write("**Intern ID:** CITS9000")

    st.subheader("Evaluation Metrics")

    st.write(
        "Accuracy, precision, recall, F1-score, and the confusion matrix "
        "were calculated in the project notebook."
    )

    st.warning(
        "The model was trained on historical European credit card transactions "
        "from September 2013. It has not been validated for current banking "
        "transactions or real-world deployment."
    )


st.divider()
st.caption("CODTECH Internship Project | Banking Fraud Detection")
