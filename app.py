"""
Wine Quality Classifier - Streamlit App
Single-file app that replicates the ML pipeline from wineQuality.ipynb:
 - Loads winequality-red.csv
 - Drops duplicate rows
 - Converts quality into a binary label (>=6 -> Good(1), else Not Good(0))
 - Trains a DecisionTreeClassifier (criterion='gini', random_state=42)
 - Evaluates with accuracy / confusion matrix / classification report
 - Lets the user enter feature values and get a live prediction
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Wine Quality Classifier",
    page_icon="🍷",
    layout="wide",
)

FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

DEFAULT_CSV_NAME = "winequality-red.csv"

# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


@st.cache_data(show_spinner=False)
def clean_and_prepare(df: pd.DataFrame):
    """Mirrors the notebook: drop duplicates, binarize quality."""
    df = df.drop_duplicates().reset_index(drop=True)
    df["quality_label"] = df["quality"].apply(lambda x: 1 if x >= 6 else 0)
    return df


@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df["quality_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = DecisionTreeClassifier(criterion="gini", random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, output_dict=False),
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }
    return model, metrics


# --------------------------------------------------------------------------------------
# Sidebar - data source
# --------------------------------------------------------------------------------------
st.sidebar.title("🍷 Wine Quality Classifier")
st.sidebar.markdown(
    "Binary classifier trained on the **Red Wine Quality** dataset "
    "(UCI). A wine is labeled **Good** if `quality >= 6`, else **Not Good**."
)

st.sidebar.subheader("1. Dataset")

if not os.path.exists(DEFAULT_CSV_NAME):
    st.title("Wine Quality Classifier")
    st.error(
        f"`{DEFAULT_CSV_NAME}` was not found next to `app.py`. "
        "Make sure the dataset file is in the same folder as this app."
    )
    st.stop()

raw_df = load_data(DEFAULT_CSV_NAME)

required_cols = set(FEATURE_COLUMNS + ["quality"])
if not required_cols.issubset(set(raw_df.columns)):
    st.error(
        f"`{DEFAULT_CSV_NAME}` doesn't have the expected wine-quality columns. "
        f"Missing: {required_cols - set(raw_df.columns)}"
    )
    st.stop()

df = clean_and_prepare(raw_df)
model, metrics = train_model(df)

st.sidebar.success(f"Loaded {len(raw_df)} rows → {len(df)} after de-duplication.")

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.title("🍷 Wine Quality Classifier")
st.caption(
    "Decision Tree model that predicts whether a red wine is **Good** "
    "(quality ≥ 6) or **Not Good**, based on its physicochemical properties."
)

tab_predict, tab_performance, tab_explore = st.tabs(
    ["🔮 Predict", "📊 Model Performance", "🔍 Explore Data"]
)

# --------------------------------------------------------------------------------------
# TAB 1: Predict
# --------------------------------------------------------------------------------------
with tab_predict:
    st.subheader("Enter wine physicochemical properties")

    stats = df[FEATURE_COLUMNS].describe()

    def slider_for(col: str, help_text: str = ""):
        col_min = float(stats.loc["min", col])
        col_max = float(stats.loc["max", col])
        col_mean = float(stats.loc["mean", col])
        step = (col_max - col_min) / 200 if col_max > col_min else 0.01
        return st.slider(
            col.title(),
            min_value=round(col_min, 4),
            max_value=round(col_max, 4),
            value=round(col_mean, 4),
            step=round(max(step, 0.001), 4),
            help=help_text,
        )

    left, mid, right = st.columns(3)

    with left:
        fixed_acidity = slider_for("fixed acidity", "Tartaric acid content (g/dm³)")
        volatile_acidity = slider_for("volatile acidity", "Acetic acid content (g/dm³)")
        citric_acid = slider_for("citric acid", "Adds freshness/flavor (g/dm³)")
        residual_sugar = slider_for("residual sugar", "Sugar left after fermentation (g/dm³)")

    with mid:
        chlorides = slider_for("chlorides", "Salt content (g/dm³)")
        free_sulfur_dioxide = slider_for("free sulfur dioxide", "Prevents microbial growth (mg/dm³)")
        total_sulfur_dioxide = slider_for("total sulfur dioxide", "Free + bound SO2 (mg/dm³)")
        density = slider_for("density", "Depends on alcohol/sugar content (g/cm³)")

    with right:
        pH = slider_for("pH", "Acidity level (0-14 scale)")
        sulphates = slider_for("sulphates", "Antimicrobial/antioxidant additive (g/dm³)")
        alcohol = slider_for("alcohol", "Alcohol content (% vol)")

    input_df = pd.DataFrame(
        [[
            fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
            chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
            pH, sulphates, alcohol,
        ]],
        columns=FEATURE_COLUMNS,
    )

    st.divider()

    predict_clicked = st.button("Predict Quality", type="primary", use_container_width=True)

    if predict_clicked:
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
        good_proba = proba[list(model.classes_).index(1)] if 1 in model.classes_ else 0.0

        col_a, col_b = st.columns([1, 1])
        with col_a:
            if prediction == 1:
                st.success("### ✅ Good Quality Wine")
            else:
                st.error("### ❌ Not Good Quality Wine")
            st.metric("Confidence (Good)", f"{good_proba * 100:.1f}%")
        with col_b:
            st.write("**Input summary**")
            st.dataframe(input_df.T.rename(columns={0: "value"}), use_container_width=True)

    with st.expander("View input as a table"):
        st.dataframe(input_df, use_container_width=True)

# --------------------------------------------------------------------------------------
# TAB 2: Model performance
# --------------------------------------------------------------------------------------
with tab_performance:
    st.subheader("Test-set performance")

    c1, c2 = st.columns([1, 2])

    with c1:
        st.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        st.write("**Classification report**")
        st.text(metrics["report"])

    with c2:
        st.write("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            metrics["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Good", "Good"],
            yticklabels=["Not Good", "Good"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig, use_container_width=True)

    st.subheader("Feature importance")
    importance_df = pd.DataFrame(
        {"feature": FEATURE_COLUMNS, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=True)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.barh(importance_df["feature"], importance_df["importance"], color="#722F37")
    ax2.set_xlabel("Importance")
    ax2.set_title("Decision Tree Feature Importance")
    st.pyplot(fig2, use_container_width=True)

# --------------------------------------------------------------------------------------
# TAB 3: Explore data
# --------------------------------------------------------------------------------------
with tab_explore:
    st.subheader("Dataset preview")
    st.dataframe(df.drop(columns=["quality_label"]), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Quality label distribution** (0 = Not Good, 1 = Good)")
        st.bar_chart(df["quality_label"].value_counts().sort_index())
    with c2:
        st.write("**Summary statistics**")
        st.dataframe(df[FEATURE_COLUMNS].describe().T, use_container_width=True)

    st.write("**Feature distributions (boxplot)**")
    fig3, ax3 = plt.subplots(figsize=(14, 6))
    sns.boxplot(data=df[FEATURE_COLUMNS], ax=ax3)
    ax3.tick_params(axis="x", rotation=90)
    st.pyplot(fig3, use_container_width=True)

    st.write("**Correlation heatmap**")
    fig4, ax4 = plt.subplots(figsize=(10, 7))
    sns.heatmap(df[FEATURE_COLUMNS + ["quality_label"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax4)
    st.pyplot(fig4, use_container_width=True)

st.sidebar.subheader("2. About")
st.sidebar.info(
    "Model: Decision Tree Classifier (gini, random_state=42)\n\n"
    "Target: quality >= 6 → Good (1), else Not Good (0)\n\n"
    "Pipeline mirrors the original wineQuality.ipynb notebook."
)