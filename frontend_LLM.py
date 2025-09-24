import streamlit as st
import requests

st.title("Sentiment Analyzer (via FastAPI)")

user_input = st.text_input("Enter a sentence to analyze")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Send request to FastAPI backend
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"text": user_input}
        )
        if response.status_code == 200:
            result = response.json()
            st.success(f"Sentiment: {result['sentiment']}")
        else:
            st.error("Error: Could not get prediction")
