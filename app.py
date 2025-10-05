import streamlit as st
import pandas as pd
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ------------------------------
# Load or train model function
# ------------------------------
@st.cache_resource
def load_or_train_model():
    # Check if model and vectorizer exist
    if os.path.exists("model.pkl") and os.path.exists("vectorizer.pkl"):
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer

    # Load dataset (ensure it's in the same folder)
    if not os.path.exists("news.csv"):
        st.error("❗ 'news.csv' not found. Please download the dataset and place it in this folder.")
        st.stop()

    df = pd.read_csv("news.csv")
    if 'text' not in df.columns or 'label' not in df.columns:
        st.error("❗ Dataset must contain 'text' and 'label' columns.")
        st.stop()

    # Encode labels: REAL -> 1, FAKE -> 0
    df = df.dropna(subset=['text', 'label'])
    df['label'] = df['label'].map({'REAL': 1, 'FAKE': 0})
    x = df['text']
    y = df['label']

    # Split data
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # Vectorize text
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    # Train model
    model = LogisticRegression()
    model.fit(x_train_vec, y_train)

    # Save model and vectorizer
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    return model, vectorizer

# ------------------------------
# Streamlit App UI
# ------------------------------
st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰 Fake News Detector")
st.write("Paste any news article or headline, and check if it's real or fake.")

# Load or train model
model, vectorizer = load_or_train_model()

# User input
news_input = st.text_area("Enter news text here:", height=200)

if st.button("Check"):
    if not news_input.strip():
        st.warning("⚠️ Please enter some news text.")
    else:
        input_vec = vectorizer.transform([news_input])
        prediction = model.predict(input_vec)[0]
        if prediction == 1:
            st.success("✅ True (Real News)")
        else:
            st.error("❌ False (Fake News)")
