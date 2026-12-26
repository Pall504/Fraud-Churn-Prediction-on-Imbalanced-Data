import streamlit as st
import pickle
import numpy as np
import faiss
import os

st.set_page_config(page_title="Fraud & Churn Prediction System", layout="wide")
st.title("Fraud & Churn Prediction System")
st.caption("LightGBM + FAISS RAG | Portfolio Demo")

@st.cache_resource
def load_artifacts():
    artifacts = {}
    with open("artifacts/fraud_model.pkl", "rb") as f:
        artifacts["fraud_model"] = pickle.load(f)
    artifacts["faiss_index"] = faiss.read_index("artifacts/policy_index.faiss")
    with open("artifacts/policy_meta.pkl", "rb") as f:
        artifacts["meta"] = pickle.load(f)
    return artifacts

artifacts = load_artifacts()

tab1, tab2 = st.tabs(["Fraud Prediction", "Policy Retrieval (RAG)"])

with tab1:
    st.subheader("Card Transaction Fraud Probability")
    feature_names = ["V1", "V2", "V3", "Amount", "Hour"]  # <-- MUST match your model
    cols = st.columns(len(feature_names))
    values = []
    for i, name in enumerate(feature_names):
        with cols[i]:
            values.append(st.number_input(name, value=0.0, key=f"f{i}"))
    if st.button("Predict Fraud"):
        prob = artifacts["fraud_model"].predict(np.array([values]))[0]
        st.metric("Fraud Probability", f"{prob:.4f}")
        st.progress(float(prob))

with tab2:
    st.subheader("Policy Retrieval via FAISS")
    query = st.text_input("Enter policy question")
    if query and st.button("Search"):
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        q_vec = embedder.encode([query]).astype("float32")
        distances, indices = artifacts["faiss_index"].search(q_vec, 3)
        for rank, idx in enumerate(indices[0]):
            st.write(f"**Top {rank+1}** (distance={distances[0][rank]:.4f})")
            st.write(artifacts["meta"][idx] if idx < len(artifacts["meta"]) else f"Doc {idx}")
