
# ============================================================
# FINRESOLVE AI
# INTELLIGENT BANKING COMPLAINT CLASSIFICATION
# AND PRIORITIZATION - FASTAPI BACKEND
# ============================================================

import re
import sys
import os
import joblib
import nltk

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ============================================================
# 1. NLTK RESOURCES
# ============================================================

# Use NLTK data bundled with the project.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NLTK_DATA_PATH = os.path.join(BASE_DIR, "nltk_data")

nltk.data.path.insert(0, NLTK_DATA_PATH)

try:
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    # Verify required resources exist
    lemmatizer.lemmatize("complaints")
    word_tokenize("banking complaint")

except LookupError as e:
    raise RuntimeError(
        "Required NLTK resources are missing. "
        "Include stopwords, punkt and wordnet in nltk_data."
    ) from e


# ============================================================
# 2. NLTK PREPROCESSING
# ============================================================

def preprocess_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Tokenization
    tokens = word_tokenize(text)

    # Stopword removal
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # Lemmatization
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return ' '.join(tokens)


def preprocess_batch(texts):

    return [
        preprocess_text(text)
        for text in texts
    ]


# ============================================================
# 3. FIX PICKLE FUNCTION REFERENCES
# ============================================================

sys.modules['__main__'].preprocess_text = preprocess_text
sys.modules['__main__'].preprocess_batch = preprocess_batch


# ============================================================
# 4. LOAD SAVED ML PIPELINE
# ============================================================

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Could not load model.pkl: {e}") from e


# ============================================================
# 5. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="FinResolve AI - Banking Complaint Classification API",
    description="Intelligent Banking Complaint Classification and Prioritization",
    version="1.0"
)


# ============================================================
# 6. INPUT SCHEMA
# ============================================================

class ComplaintInput(BaseModel):

    complaint_text: str = Field(
        ...,
        min_length=5,
        description="Customer banking complaint"
    )


# ============================================================
# 7. PRIORITY MAPPING
# ============================================================

priority_mapping = {

    "Fraud & Identity Theft": "Critical",

    "Credit Reporting": "High",

    "Debt Collection": "High",

    "Mortgage Issues": "High",

    "Loan Repayment & Servicing": "High",

    "Bank Account & Deposits": "Medium",

    "Credit Card Issues": "Medium",

    "Payments, Fees & Transactions": "Medium",

    "Loans & Lending": "Medium",

    "Customer Service & Other Issues": "Low"
}


# ============================================================
# 8. HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "project": "FinResolve AI",
        "message": "Banking Complaint Classification API",
        "status": "Running Successfully"
    }


# ============================================================
# 9. PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict(data: ComplaintInput):

    complaint = data.complaint_text.strip()

    if not complaint:

        raise HTTPException(
            status_code=400,
            detail="Complaint text cannot be empty"
        )

    try:

        # Predict complaint category
        # Pipeline automatically performs:
        # NLTK preprocessing -> TF-IDF -> Linear SVM

        prediction = model.predict([complaint])[0]

        # Assign priority
        priority = priority_mapping.get(
            str(prediction),
            "Unclassified"
        )

        return {
            "complaint_text": complaint,
            "output_label": str(prediction),
            "priority_level": priority
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ============================================================
# 10. API HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }
