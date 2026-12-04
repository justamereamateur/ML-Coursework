from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Motorbike Accident Severity", layout="wide")

HERE = Path(__file__).parent
CODE = HERE / "code"
OUT = HERE / "outputs"      # created by build_outputs.py (runs the code files once)


def show_code(name, title):
    with st.expander(title, expanded=True):
        st.code((CODE / f"{name}.py").read_text(), language="python")


def show_text(name):
    text = (OUT / f"{name}_text.txt").read_text()
    if text.strip():
        st.text(text)


def show_tables(name):
    for file in sorted(OUT.glob(f"{name}_table_*.csv")):
        st.dataframe(pd.read_csv(file, index_col=0))


def show_figures(name):
    for file in sorted(OUT.glob(f"{name}_fig_*.png")):
        st.image(str(file))


# ---------------- left menu ----------------
st.sidebar.title("Motorbike Accident Severity")
st.sidebar.caption("Predicting No Accident / Moderate / Severe (Bangladesh)")
page = st.sidebar.radio("Pages", ["1. Data exploration", "2. Preprocessing choices",
                                  "3. Model training / inference", "4. Evaluation"])

# ---------------- page 1 ----------------
if page.startswith("1"):
    st.header("1. Data exploration")
    st.write("Dataset: Motorbike Accident Severity Analysis (Mendeley Data, "
             "https://data.mendeley.com/datasets/rm8t8kmhpj/3). Target: `Accident_Severity` with 3 classes.")
    show_code("1_data_exploration", "Code (Parts A and B)")
    st.subheader("Output")
    show_text("1_data_exploration")
    show_tables("1_data_exploration")
    show_figures("1_data_exploration")

# ---------------- page 2 ----------------
elif page.startswith("2"):
    st.header("2. Preprocessing choices")
    st.markdown("""
- **Empty rows:** 2 completely empty rows are dropped before splitting (they carry no information).
- **Target:** kept as one column, never scaled or encoded.
- **Numeric features:** median imputation, then `StandardScaler`.
- **Categorical features:** most-frequent imputation, then `OneHotEncoder`.
- **Split:** 80% train / 20% test, stratified, `random_state=42`.
- **No leakage:** imputer, scaler and encoder are inside a `Pipeline`, so they are fitted on the training set only and only applied to the test set.
""")
    show_code("2_preprocessing", "Code (Part C)")
    st.subheader("Output")
    show_text("2_preprocessing")

# ---------------- page 3 ----------------
elif page.startswith("3"):
    st.header("3. Model training / inference")
    st.write("Three algorithms (linear, distance-based, probabilistic), each as a baseline and as a tuned model "
             "(`GridSearchCV`, 5-fold `StratifiedKFold`, `scoring='f1_macro'`).")
    show_code("3_model_training", "Code (Part D)")
    st.subheader("Training output (test-set metrics and best hyperparameters)")
    show_text("3_model_training")
    st.subheader("Inference example: 5 unseen test rows")
    show_tables("3_model_training")

# ---------------- page 4 ----------------
else:
    st.header("4. Evaluation")
    st.write("All metrics are computed on the held-out test set. Precision, recall and F1 are macro-averaged over the 3 classes; "
             "TPR and TNR are computed one class against the rest and averaged; AUC is one-vs-rest.")
    show_code("4_evaluation", "Code (TPR, TNR, AUC and the other metrics)")
    st.subheader("Metrics of all models")
    show_tables("4_evaluation")
    st.subheader("Confusion matrices")
    figs = sorted((OUT).glob("3_model_training_fig_*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            col.image(str(f))
