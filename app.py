import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
df = pd.read_csv("spam_dataset.csv")

X = df["text"]
y = df["label"]

# Vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vectorized, y)

st.title("Spam Email Classifier")

st.write("Detect whether a message is spam or not")

message = st.text_area("Enter a message")

if st.button("Check"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        message_vector = vectorizer.transform([message])
        prediction = model.predict(message_vector)[0]

        if prediction == "spam":
            st.error("This message is SPAM")
        else:
            st.success("This message is NOT spam")