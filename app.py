

import streamlit as st
import joblib
import plotly.figure_factory as ff
from sklearn.metrics import confusion_matrix

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load model
model = joblib.load("Models/random_forest_model.pkl")

# Main heading
st.title("💳 Credit Card Fraud Detection System")
st.markdown(
    """
    <style>
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.write("An ML-based system to identify potentially fraudulent transactions.")

st.divider()

# Sidebar
st.sidebar.title("About Project")
if "history" not in st.session_state:
    st.session_state.history = []
st.sidebar.info(
    "This application uses a Random Forest "
    "Machine Learning model to classify transactions."
)

st.sidebar.write("Model: Random Forest")
st.sidebar.write("Algorithm: Supervised Learning")
st.sidebar.divider()

st.sidebar.subheader("How It Works")

st.sidebar.write("1. Enter transaction details.")

st.sidebar.write("2. Click Check Transaction.")

st.sidebar.write("3. The ML model analyses the details.")

st.sidebar.write("4. View the prediction result.")

# Input section
st.header("🔍 Transaction Details")
st.divider()

st.header("📊 Model Performance Dashboard")
st.subheader("📌 Dataset Overview")

col1, col2 = st.columns(2)

col1.metric("Total Test Transactions", "56,746")
col2.metric("Fraud Transactions", "95")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "99.85%")
col2.metric("Precision", "54%")
col3.metric("Recall", "81%")
col4.metric("F1-Score", "65%")
time = st.number_input("Transaction Time", min_value=0.0)

st.subheader("Transaction Features")

features = {}

col1, col2 = st.columns(2)

for i in range(1, 29):
    with col1 if i <= 14 else col2:
        features[f"V{i}"] = st.number_input(
            f"V{i}", value=0.0, key=f"v{i}"
        )

amount = st.number_input("Transaction Amount", min_value=0.0)

st.divider()

# Prediction
if st.button("Check Transaction", type="primary"):

    input_data = [[time] + list(features.values()) + [amount]]

    prediction = model.predict(input_data)

    if prediction[0] == 0:
        result = "Genuine"
        st.success("✅ Genuine Transaction")
    else:
        result = "Fraud"
        st.error("⚠️ Fraudulent Transaction")

    st.session_state.history.append({
        "Time": time,
        "Amount": amount,
        "Prediction": result
    })

st.divider()
import plotly.graph_objects as go

st.header("📊 Confusion Matrix")

cm = [[56586, 65],
      [18, 77]]

fig = go.Figure(data=go.Heatmap(
    z=cm,
    x=["Predicted Genuine", "Predicted Fraud"],
    y=["Actual Genuine", "Actual Fraud"],
    colorscale="Blues",
    text=cm,
    texttemplate="%{text}",
    showscale=True
))

fig.update_layout(
    title="Random Forest Confusion Matrix",
    xaxis_title="Predicted Values",
    yaxis_title="Actual Values"
)

st.plotly_chart(fig, use_container_width=True)
st.header("📈 Fraud vs Genuine Transactions")

import plotly.express as px

transaction_data = {
    "Transaction Type": ["Genuine", "Fraud"],
    "Count": [56651, 95]
}

fig = px.pie(
    transaction_data,
    names="Transaction Type",
    values="Count",
    title="Distribution of Transactions",
    hole=0.4,
    color="Transaction Type",
    color_discrete_map={
        "Genuine": "green",
        "Fraud": "red"
    }
)

st.plotly_chart(fig, use_container_width=True)
st.header("📋 Prediction History")

if st.session_state.history:
    st.dataframe(st.session_state.history)
else:
    st.info("No transactions checked yet.")
st.caption("Developed using Python, Streamlit and Machine Learning.")

if st.button("Clear Prediction History"):
    st.session_state.history = []
    st.success("Prediction history cleared successfully!")
