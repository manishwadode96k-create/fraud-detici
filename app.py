import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Fraud Detection", page_icon="💳")

@st.cache_resource
def load():
    return joblib.load("fraud_model.joblib"), joblib.load("features.joblib")

model, features = load()

st.title("💳 Credit Card Fraud Detection")
st.write("Upload a CSV with the same columns as the training data (Time, V1-V28, Amount).")

file = st.file_uploader("Upload CSV", type="csv")

if file:
    data = pd.read_csv(file)

    missing = [c for c in features if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

    prob = model.predict_proba(data[features])[:, 1]

    threshold = st.slider("Fraud threshold", 0.1, 0.9, 0.5, 0.05)
    data["Fraud_Probability"] = prob.round(4)
    data["Prediction"] = ["FRAUD" if p >= threshold else "Legit" for p in prob]

    c1, c2 = st.columns(2)
    c1.metric("Transactions", len(data))
    c2.metric("Flagged as fraud", int((prob >= threshold).sum()))

    st.dataframe(data)
    st.download_button("Download results", data.to_csv(index=False), "results.csv")
