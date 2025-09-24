# Sentiment Analysis (Baseline SVC + LLM DistilBERT)

This project implements two sentiment analysis pipelines:

1. **Baseline Model**  
   - Uses TF-IDF vectorizer + SVC classifier  
   - Preprocessing with NLTK (stopwords, stemming, tokenization)  
   - FastAPI backend + Streamlit frontend  

2. **LLM Model (DistilBERT)**  
   - Fine-tuned DistilBERT on reply classification dataset  
   - PyTorch + Hugging Face Transformers  
   - FastAPI backend + Streamlit frontend  

---

## 📂 Project Structure

```

.
├── app\_baseline.py       # FastAPI backend for Baseline SVC
├── frontend\_baseline.py  # Streamlit frontend for Baseline
├── app\_LLM.py            # FastAPI backend for DistilBERT model
├── frontend\_LLM.py       # Streamlit frontend for DistilBERT
├── classifier\_LLM.ipynb  # Notebook to train & save DistilBERT
├── sentiment\_model/      # Saved fine-tuned LLM model + tokenizer
├── vectorizer.pkl        # Saved TF-IDF vectorizer (Baseline)
├── svc.pkl               # Saved SVC model (Baseline)
├── requirements.txt      # Dependencies (combined for both)
├── Dockerfile            # Docker build file
└── README.md             # This file

````

---

### 1. Install dependencies
```bash
pip install -r requirements.txt
````

### 2. Run Baseline model (FastAPI)

```bash
uvicorn app_baseline:app --reload --port 8000
```

* API available at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Run frontend for Baseline:

```bash
streamlit run frontend_baseline.py
```

### 3. Run LLM model (FastAPI)

```bash
uvicorn app_LLM:app --reload --port 8000
```

* API available at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Run frontend for LLM:

```bash
streamlit run frontend_LLM.py
```

