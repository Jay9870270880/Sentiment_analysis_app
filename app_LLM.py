# app.py
from fastapi import FastAPI
from pydantic import BaseModel , Field
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
from typing import Annotated

app = FastAPI(title="Sentiment Analysis API")

# Load model + tokenizer
save_dir = "sentiment_model"
model = DistilBertForSequenceClassification.from_pretrained(save_dir)
tokenizer = DistilBertTokenizer.from_pretrained(save_dir)
model.eval()

# Labels
id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Request schema
class TextIn(BaseModel):
    text: Annotated[str , Field(... , description='Sentiment or reply in string' , examples=['I do not like this Game']) ]

def predict(text: str):
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
        pred_id = torch.argmax(outputs.logits, dim=1).item()
    
    return id2label[pred_id]


@app.post("/predict")
def get_prediction(data: TextIn):
    sentiment = predict(data.text)
    return {"text": data.text, "sentiment": sentiment}
