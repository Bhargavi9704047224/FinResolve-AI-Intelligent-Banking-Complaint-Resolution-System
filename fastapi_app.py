
# ============================================================
# FINRESOLVE AI
# INTELLIGENT BANKING COMPLAINT CLASSIFICATION
# AND PRIORITIZATION RECOMMENDATION
# FASTAPI BACKEND
# ============================================================

import os
import re
import joblib
import nltk

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
NLTK_DATA_PATH = os.path.join(BASE_DIR, "nltk_data")

# Load NLTK resources bundled with the project
nltk.data.path.insert(0, NLTK_DATA_PATH)

# ------------------------------------------------------------
# 2. LOAD PREPROCESSING RESOURCES
# ------------------------------------------------------------

try:
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()

except LookupError as error:
    raise RuntimeError(
        "NLTK stopwords not found. Add the nltk_data/corpora/stopwords "
        "folder to your project and redeploy."
    ) from error

# ------------------------------------------------------------
# 3. LOAD TRAINED MODEL
# ------------------------------------------------------------

try:
    model = joblib.load(MODEL_PATH)
except Exception as error:
    raise RuntimeError(
        f"Could not load model.pkl: {error}"
    ) from error

# ------------------------------------------------------------
# 4. FASTAPI INITIALIZATION
# ------------------------------------------------------------

app = FastAPI(
    title="FinResolve AI",
    description=(
        "Intelligent Banking Complaint Classification "
        "and Prioritization Recommendation System"
    ),
    version="1.0.0"
)

# ------------------------------------------------------------
# 5. REQUEST SCHEMA
# ------------------------------------------------------------

class ComplaintRequest(BaseModel):
    complaint: str = Field(
        ...,
        min_length=5,
        description="Enter the banking complaint narrative"
    )

# ------------------------------------------------------------
# 6. TEXT PREPROCESSING
# ------------------------------------------------------------

def preprocess_text(text: str) -> str:

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove numbers and special characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    words = text.split()

    # Remove stopwords and apply stemming
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# ------------------------------------------------------------
# 7. COMPLAINT PRIORITY RECOMMENDATION
# ------------------------------------------------------------

def get_priority(category: str):

    priority_mapping = {
        "Fraud & Identity Theft": {
            "priority": "Critical",
            "recommendation": (
                "Escalate immediately to the fraud investigation team. "
                "Review suspicious transactions and take appropriate "
                "account-protection measures."
            )
        },

        "Mortgage Issues": {
            "priority": "High",
            "recommendation": (
                "Forward the complaint to the mortgage resolution team "
                "for urgent review of loan and payment-related concerns."
            )
        },

        "Debt Collection": {
            "priority": "High",
            "recommendation": (
                "Review collection practices, verify outstanding balances, "
                "and forward the complaint to the debt resolution team."
            )
        },

        "Credit Reporting": {
            "priority": "High",
            "recommendation": (
                "Verify the reported credit information and investigate "
                "any inaccurate entries with the credit reporting team."
            )
        },

        "Bank Account & Deposits": {
            "priority": "Medium",
            "recommendation": (
                "Review account activity, transaction records, and "
                "deposit-related concerns."
            )
        },

        "Payments, Fees & Transactions": {
            "priority": "Medium",
            "recommendation": (
                "Verify transaction details, investigate disputed charges, "
                "and check applicable fees."
            )
        },

        "Loan Repayment & Servicing": {
            "priority": "Medium",
            "recommendation": (
                "Review repayment history, loan statements, and servicing "
                "records to identify the issue."
            )
        },

        "Credit Card Issues": {
            "priority": "Medium",
            "recommendation": (
                "Review credit card transactions, billing statements, "
                "and disputed charges."
            )
        },

        "Loans & Lending": {
            "priority": "Medium",
            "recommendation": (
                "Forward the complaint to the lending team to review "
                "loan terms, application status, and related concerns."
            )
        },

        "Customer Service & Other Issues": {
            "priority": "Normal",
            "recommendation": (
                "Forward the complaint to customer support for review "
                "and resolution."
            )
        }
    }

    return priority_mapping.get(
        category,
        {
            "priority": "Normal",
            "recommendation": (
                "Forward the complaint to the appropriate support team "
                "for manual review."
            )
        }
    )

# ------------------------------------------------------------
# 8. ROOT ENDPOINT
# ------------------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to FinResolve AI",
        "status": "API is running",
        "docs": "/docs"
    }

# ------------------------------------------------------------
# 9. HEALTH CHECK
# ------------------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "preprocessing_loaded": stop_words is not None
    }

# ------------------------------------------------------------
# 10. COMPLAINT PREDICTION
# ------------------------------------------------------------

@app.post("/predict")
def predict_complaint(request: ComplaintRequest):

    try:

        complaint = request.complaint.strip()

        if not complaint:
            raise HTTPException(
                status_code=400,
                detail="Complaint cannot be empty."
            )

        # Preprocess complaint
        processed_complaint = preprocess_text(complaint)

        if not processed_complaint:
            raise HTTPException(
                status_code=400,
                detail="Please enter a meaningful complaint."
            )

        # Predict category
        prediction = model.predict([processed_complaint])[0]

        category = str(prediction)

        # Generate priority and recommendation
        result = get_priority(category)

        return {
            "success": True,
            "original_complaint": complaint,
            "predicted_category": category,
            "priority": result["priority"],
            "recommendation": result["recommendation"]
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

# ------------------------------------------------------------
# 11. RUN LOCALLY
# ------------------------------------------------------------

# Run using:
# uvicorn fastapi_app:app --reload
