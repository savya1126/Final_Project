import joblib
import streamlit as st
import os

st.set_page_config(page_title="Spam Email Detector", page_icon="📧")

MODEL_PATH = "logistic_regression_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
SPAM_THRESHOLD = 0.30  # mark as spam if spam probability is 30% or higher


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


missing = [p for p in (MODEL_PATH, VECTORIZER_PATH) if not os.path.exists(p)]
if missing:
    st.error(f"Missing file(s): {', '.join(missing)}. Put them in the same folder as app.py.")
    st.stop()

try:
    model, vectorizer = load_artifacts()
except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.info("Re-create the .pkl files with the same scikit-learn version you run this app with.")
    st.stop()


# ---------- UI ----------
st.title("📧 Spam Email Detector")

subject = st.text_input("Subject", key="subject")
message = st.text_area("Email body", height=220, key="message")

if st.button("Check email", type="primary"):
    if not subject.strip() and not message.strip():
        st.warning("Please enter a subject and/or a message.")
    else:
        email_text = subject + " " + message
        email_vec = vectorizer.transform([email_text])

        spam_idx = list(model.classes_).index(1)
        spam_prob = float(model.predict_proba(email_vec)[0][spam_idx])

        if spam_prob >= SPAM_THRESHOLD:
            st.error(f"🚨 SPAM  (spam probability: {spam_prob:.1%})")
        else:
            st.success(f"✅ NOT SPAM  (spam probability: {spam_prob:.1%})")
        st.progress(spam_prob)