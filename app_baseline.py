from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

ps = PorterStemmer()

# Load vectorizer and model
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('svc.pkl', 'rb'))

# FastAPI app
app = FastAPI(title="Baseline SVC Sentiment API")

# Request schema
class TextIn(BaseModel):
    text: str

# Text preprocessing
def transform_text(text: str):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [i for i in tokens if i.isalnum()]
    text_filtered = []
    for i in tokens:
        if i == 'not':
            text_filtered.append(i)
        elif i not in stopwords.words('english') and i not in string.punctuation:
            text_filtered.append(i)
    stemmed = [ps.stem(i) for i in text_filtered]
    return ' '.join(stemmed)

# Prediction function
def predict(text: str):
    transformed = transform_text(text)
    vector_input = tfidf.transform([transformed]).toarray()
    pred = model.predict(vector_input)[0]
    id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}
    return id2label[pred]

# FastAPI endpoint
@app.post("/predict")
def get_prediction(data: TextIn):
    sentiment = predict(data.text)
    return {"text": data.text, "sentiment": sentiment}
