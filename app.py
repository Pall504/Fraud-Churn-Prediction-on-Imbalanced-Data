import streamlit as st
import pickle
import numpy as np
import os

# Safe import for FAISS so app does not crash at startup
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

st.set_page_config(page_title="Fraud & Churn Prediction System", layout="wide")
st.title("Fraud & Churn Prediction System")
st.caption("LightGBM + Graph Features + FAISS RAG + Agent Tool Calling")

@st.cache_resource
def load_artifacts():
    artifacts = {}
    
    # 1. Load Fraud Model
    fraud_path = "artifacts/fraud_model.pkl"
    if os.path.exists(fraud_path):
        with open(fraud_path, "rb") as f:
            artifacts["fraud_model"] = pickle.load(f)
    else:
        artifacts["fraud_model"] = None

    # 2. Load Churn Model
    churn_path = "artifacts/churn_model.pkl"
    if os.path.exists(churn_path):
        with open(churn_path, "rb") as f:
            artifacts["churn_model"] = pickle.load(f)
    else:
        artifacts["churn_model"] = None

    # 3. Load FAISS Index
    if FAISS_AVAILABLE and os.path.exists("artifacts/policy_index.faiss"):
        artifacts["faiss_index"] = faiss.read_index("artifacts/policy_index.faiss")
    else:
        artifacts["faiss_index"] = None

    # 4. Load Policy Metadata
    meta_path = "artifacts/policy_meta.pkl"
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            artifacts["meta"] = pickle.load(f)
    else:
        artifacts["meta"] = []

    return artifacts

artifacts = load_artifacts()

tab1, tab2, tab3 = st.tabs(["Fraud Prediction", "Churn Prediction", "Policy Retrieval (RAG)"])

# ---------------- TAB 1: FRAUD ----------------
with tab1:
    st.subheader("Card Transaction Fraud Probability")
    if artifacts["fraud_model"] is None:
        st.warning("fraud_model.pkl not found in artifacts/ folder.")
    else:
        feature_names = ["V1", "V2", "V3", "Amount", "Hour"]
        cols = st.columns(len(feature_names))
        values = []
        for i, name in enumerate(feature_names):
            with cols[i]:
                values.append(st.number_input(name, value=0.0, key=f"fraud_{i}"))
        
        if st.button("Predict Fraud"):
            X = np.array([values])
            try:
                prob = artifacts["fraud_model"].predict(X)[0]
                st.metric("Fraud Probability", f"{prob:.4f}")
                st.progress(min(max(float(prob), 0.0), 1.0))
            except Exception as e:
                st.error(f"Prediction error (check feature count): {e}")

# ---------------- TAB 2: CHURN ----------------
with tab2:
    st.subheader("Customer Churn Probability")
    if artifacts["churn_model"] is None:
        st.warning("churn_model.pkl not found in artifacts/ folder.")
    else:
        feature_names = ["Tenure", "MonthlyCharges", "TotalCharges"]
        cols = st.columns(len(feature_names))
        values = []
        for i, name in enumerate(feature_names):
            with cols[i]:
                values.append(st.number_input(name, value=0.0, key=f"churn_{i}"))
        
        if st.button("Predict Churn"):
            X = np.array([values])
            try:
                prob = artifacts["churn_model"].predict_proba(X)[0][1]
                st.metric("Churn Probability", f"{prob:.4f}")
                st.progress(min(max(float(prob), 0.0), 1.0))
            except Exception as e:
                st.error(f"Prediction error (check feature count): {e}")

# ---------------- TAB 3: RAG ----------------
with tab3:
    st.subheader("Policy Retrieval via FAISS")
    if not FAISS_AVAILABLE:
        st.error("FAISS is not installed properly on this server.")
    elif artifacts["faiss_index"] is None:
        st.warning("policy_index.faiss not found in artifacts/ folder.")
    else:
        query = st.text_input("Enter policy question")
        if query and st.button("Search"):
            try:
                from sentence_transformers import SentenceTransformer
                embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                q_vec = embedder.encode([query]).astype("float32")
                distances, indices = artifacts["faiss_index"].search(q_vec, 3)
                for rank, idx in enumerate(indices[0]):
                    st.markdown(f"**Top {rank+1}** (distance={distances[0][rank]:.4f})")
                    doc = artifacts["meta"][idx] if idx < len(artifacts["meta"]) else f"Document {idx}"
                    st.write(doc)
            except Exception as e:
                st.error(f"RAG error: {e}")
