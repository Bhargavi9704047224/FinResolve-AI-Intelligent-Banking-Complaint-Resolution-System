
# ResolveFi AI
### Intelligent Banking Complaint Classification, Prioritization & Resolution Recommendation System

## Project Overview
ResolveFi AI is a Machine Learning-based application that classifies banking customer complaints into 10 categories, identifies complaint priorities, and provides recommended resolution steps.

## Key Features
- Classifies banking complaints into 10 categories.
- Predicts complaint categories using NLP.
- Identifies complaint priority levels.
- Provides resolution recommendations.
- Interactive Streamlit interface.
- FastAPI backend for model predictions.

## Technologies Used
- Python
- Pandas, NumPy
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Linear Support Vector Machine (SVM)
- FastAPI
- Streamlit
- Joblib

## Machine Learning Workflow
1. Data collection
2. Text preprocessing
3. TF-IDF feature extraction
4. Model comparison
5. Hyperparameter tuning
6. Model evaluation
7. Complaint classification
8. Priority assignment and resolution recommendations

## Model Performance
Best Model: Linear SVM

Accuracy: 84.00%

Macro F1-Score: 0.6373

## Project Structure
- train.py - Data preprocessing, model training and hyperparameter tuning
- fastapi_app.py - FastAPI backend
- app.py - Streamlit frontend
- test.py - Model and API testing
- model.pkl - Trained machine learning pipeline

## How to Run

Install dependencies:

pip install -r requirements.txt

Train the model:

python train.py

Start FastAPI:

uvicorn fastapi_app:app --reload

Start Streamlit:

streamlit run app.py

## Author
Godugunoori Bhargavi
