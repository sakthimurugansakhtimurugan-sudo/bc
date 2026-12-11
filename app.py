
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Hospital Patient Prediction",
    page_icon="🏥",
    layout="wide"
)

# HOSPITAL TITLE
st.title("🏥 Hospital Patient Prediction System")
st.write("Machine Learning Based Patient Classification")

# SIDEBAR
st.sidebar.title("🏥 Hospital Dashboard")
st.sidebar.success("ML Prediction System")
st.sidebar.write("Dataset: Breast Cancer")
st.sidebar.write("Models: Logistic Regression, Decision Tree, KNN")

# FEATURES
features = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean"
]

# LOAD DATASET AUTOMATICALLY
@st.cache_data
def load_data():
    df = pd.read_csv("data-selected-columns.csv")
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Dataset not found! Keep data-selected-columns.csv "
        "in the same folder as app.py."
    )
    st.stop()

# DATASET OVERVIEW
st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Total Columns", len(df.columns))
col3.metric("Missing Values", int(df.isnull().sum().sum()))

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

# DATA CLEANING
required = features + ["diagnosis"]

missing = [c for c in required if c not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

df = df[required].copy()
df = df.drop_duplicates()

for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["diagnosis"] = (
    df["diagnosis"].astype(str).str.strip().str.upper()
)

df = df.dropna()
df = df[df["diagnosis"].isin(["B", "M"])]

if len(df) < 10 or df["diagnosis"].nunique() != 2:
    st.error("Insufficient valid dataset.")
    st.stop()

st.success("Data Cleaning Completed Successfully!")

# INPUT AND TARGET
X = df[features]
y = df["diagnosis"].map({"B": 0, "M": 1})

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# MACHINE LEARNING MODELS
st.header("🤖 Model Training")

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ])
}

results = {}
trained_models = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)

    results[name] = accuracy * 100
    trained_models[name] = model

    st.write(
        name,
        ":",
        f"{accuracy * 100:.2f}%"
    )

# ACCURACY COMPARISON
st.header("📈 Model Accuracy Comparison")

accuracy_df = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": list(results.values())
})

st.dataframe(accuracy_df, use_container_width=True)

st.bar_chart(
    accuracy_df.set_index("Model")
)

# BEST MODEL
best_name = max(results, key=results.get)
best_model = trained_models[best_name]

st.success(
    f"Best Model: {best_name} "
    f"({results[best_name]:.2f}%)"
)

# CLASSIFICATION REPORT
st.subheader("Model Evaluation")

best_pred = best_model.predict(X_test)

st.text(
    classification_report(
        y_test,
        best_pred,
        target_names=["Benign", "Malignant"]
    )
)

# DOWNLOAD TRAINED MODEL
st.header("💾 Download Trained Model")

model_data = {
    "model": best_model,
    "features": features
}

buffer = io.BytesIO()
joblib.dump(model_data, buffer)
buffer.seek(0)

st.download_button(
    label="⬇ Download ML Model",
    data=buffer,
    file_name="hospital_model.pkl",
    mime="application/octet-stream"
)

# PATIENT PREDICTION
st.divider()

st.header("🏥 Patient Prediction")

st.write("Enter Patient Medical Test Values")

# PATIENT INPUT FORM
with st.form("patient_form"):

    col1, col2 = st.columns(2)

    patient_values = {}

    for i, feature in enumerate(features):

        with (col1 if i % 2 == 0 else col2):

            patient_values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=0.0,
                value=float(X[feature].median()),
                format="%.5f"
            )

    predict = st.form_submit_button(
        "🔍 Predict Patient Result",
        use_container_width=True
    )

# PREDICTION RESULT
if predict:

    patient_df = pd.DataFrame(
        [patient_values],
        columns=features
    )

    prediction = best_model.predict(patient_df)[0]

    st.subheader("🔬 Prediction Result")

    if prediction == 0:

        st.success("MODEL OUTPUT: BENIGN (B)")

    else:

        st.error("MODEL OUTPUT: MALIGNANT (M)")

    st.write("Selected Model:", best_name)

    st.write(
        "Model Test Accuracy:",
        f"{results[best_name]:.2f}%"
    )

    st.warning(
        "This is an educational ML demonstration, "
        "not a medical diagnosis. Consult a qualified "
        "healthcare professional for medical interpretation."
    )

st.divider()

st.caption("Hospital Patient Prediction System | Machine Learning Project")
