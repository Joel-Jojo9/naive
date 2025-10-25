import io
import os
import numpy as np
import pandas as pd
import streamlit as st

# ---------- Page config ----------
st.set_page_config(page_title="Spam Classifier", page_icon="📧", layout="centered")

# ---------- Helpers ----------
@st.cache_resource
def load_artifacts(vec_path="count_vectorizer.pkl", model_path="naive_bayes_model.pkl"):
    import joblib, pickle

    # Try joblib first (often used), fallback to pickle
    with open(vec_path, "rb") as f:
        try:
            vectorizer = joblib.load(f)
        except Exception:
            f.seek(0)
            vectorizer = pickle.load(f)

    with open(model_path, "rb") as f:
        try:
            model = joblib.load(f)
        except Exception:
            f.seek(0)
            model = pickle.load(f)

    return vectorizer, model

def predict_texts(texts, vectorizer, model):
    # texts: list[str]
    X = vectorizer.transform(texts)
    # Prefer predict_proba if available; fallback to decision_function; else 0/1 only
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        # scale decision scores to 0-1 with logistic for display (approx)
        scores = model.decision_function(X)
        proba = 1 / (1 + np.exp(-scores))
    preds = model.predict(X)
    return preds, proba

# ---------- Load vectorizer & model ----------
ERR = None
try:
    VEC, CLF = load_artifacts("count_vectorizer.pkl", "naive_bayes_model.pkl")
except Exception as e:
    ERR = str(e)

# ---------- UI ----------
st.title("📧 Spam Classifier (Naive Bayes)")
st.caption("Type a message or upload a CSV to classify spam vs ham.")

if ERR:
    st.error(
        "Failed to load `vectorizer.pkl` or `model.pkl`.\n\n"
        f"Details: {ERR}\n\n"
        "Make sure both files are in the same folder as `app.py` and were saved with scikit-learn/joblib/pickle."
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    label_spam = st.text_input("Spam label name (as trained)", value="spam")
    label_ham = st.text_input("Ham label name (as trained)", value="ham")
    threshold = st.slider("Spam probability threshold", 0.0, 1.0, 0.5, 0.01)
    st.markdown(
        "If your model returns probabilities, messages with **P(spam) ≥ threshold** "
        "are shown as *spam*."
    )

# ---------- Single text inference ----------
st.subheader("🔎 Try a single message")
example = "Congratulations! You’ve won a $1000 gift card. Click here to claim."
user_text = st.text_area("Message text", value=example, height=120, placeholder="Paste SMS/email body...")

col1, col2 = st.columns([1,1])
with col1:
    run_single = st.button("Classify message", use_container_width=True)
with col2:
    clear = st.button("Clear", use_container_width=True)
if clear:
    st.experimental_rerun()

if run_single and user_text.strip():
    preds, proba = predict_texts([user_text], VEC, CLF)
    pred_raw = preds[0]

    # Map to spam/ham labels if model uses {0,1}
    def map_label(y):
        # try to infer labels
        if isinstance(pred_raw, (np.integer, int)):
            return label_spam if y == 1 else label_ham
        return y  # already string labels

    label = map_label(preds[0])

    st.markdown("**Prediction:**")
    if proba is not None:
        p = float(proba[0])
        is_spam = p >= threshold
        shown_label = label_spam if is_spam else label_ham
        st.metric("Result", shown_label, help=f"P(spam) = {p:.3f}")
        st.progress(min(max(p, 0.0), 1.0))
        with st.expander("Details"):
            st.write({"predicted_label_model": str(pred_raw), "p_spam": p, "threshold": threshold})
    else:
        st.metric("Result", str(label))
        st.info("Model does not expose probabilities; showing label only.")

# ---------- Batch CSV inference ----------
st.subheader("📄 Batch classify from CSV")
st.write("Upload a CSV with a text column. Default column name is **text** (you can change below).")
text_col = st.text_input("Name of the text column in your CSV", value="text")
csv_file = st.file_uploader("Upload CSV", type=["csv"])

if csv_file is not None:
    try:
        df = pd.read_csv(csv_file)
        if text_col not in df.columns:
            st.error(f"Column `{text_col}` not found. Available columns: {list(df.columns)}")
        else:
            if st.button("Run batch prediction", use_container_width=True):
                texts = df[text_col].fillna("").astype(str).tolist()
                preds, proba = predict_texts(texts, VEC, CLF)

                # Build output DataFrame
                out = df.copy()
                # map numeric labels to spam/ham for display
                def to_label(y):
                    if isinstance(y, (np.integer, int)):
                        return label_spam if y == 1 else label_ham
                    return y
                out["prediction"] = [to_label(y) for y in preds]
                if proba is not None:
                    out["p_spam"] = proba
                    out["threshold"] = threshold
                    out["final_label"] = np.where(out["p_spam"] >= threshold, label_spam, label_ham)
                else:
                    out["p_spam"] = np.nan
                    out["final_label"] = out["prediction"]

                st.success("Done! Preview below:")
                st.dataframe(out.head(20), use_container_width=True)

                # download
                buffer = io.StringIO()
                out.to_csv(buffer, index=False)
                st.download_button(
                    "Download predictions as CSV",
                    data=buffer.getvalue(),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
    except Exception as e:
        st.error(f"Could not read the CSV: {e}")

# ---------- Footer ----------
st.divider()
st.caption(
    "Tip: For best results, the text preprocessing during training and inference must match. "
    "If you used custom cleaning before vectorization, apply the same here or re-fit your vectorizer with that pipeline."
)
