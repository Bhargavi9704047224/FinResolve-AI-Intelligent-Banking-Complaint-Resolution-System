
# ============================================================
# FINRESOLVE AI - INTELLIGENT BANKING COMPLAINT CLASSIFICATION AND PRIORITIZATION
# NLTK PREPROCESSING + TF-IDF + ML MODEL COMPARISON + LINEAR SVM HYPERPARAMETER TUNING
# ============================================================

# 1. IMPORT LIBRARIES

import re
import nltk
import joblib
import pandas as pd
import numpy as np

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# 2. DOWNLOAD NLTK RESOURCES

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')


# 3. LOAD DATASET

df = pd.read_csv("cfpb_complaints_100k.csv")

df = df[[
    'consumer_complaint_narrative',
    'issue',
    'product',
    'sub_product',
    'sub_issue'
]]

print("Dataset Shape:", df.shape)


# 4. MAP ISSUE LABELS INTO 10 CATEGORIES

issue_mapping = {

    # 1. Credit Reporting
    "Incorrect information on your report": "Credit Reporting",
    "Problem with a credit reporting company's investigation into an existing problem": "Credit Reporting",
    "Improper use of your report": "Credit Reporting",
    "Unable to get your credit report or credit score": "Credit Reporting",
    "Credit monitoring or identity theft protection services": "Credit Reporting",
    "Identity theft protection or other monitoring services": "Credit Reporting",
    "Problem with fraud alerts or security freezes": "Credit Reporting",

    # 2. Debt Collection
    "Attempts to collect debt not owed": "Debt Collection",
    "Cont'd attempts collect debt not owed": "Debt Collection",
    "Written notification about debt": "Debt Collection",
    "Disclosure verification of debt": "Debt Collection",
    "Communication tactics": "Debt Collection",
    "False statements or representation": "Debt Collection",
    "Took or threatened to take negative or legal action": "Debt Collection",
    "Threatened to contact someone or share information improperly": "Debt Collection",

    # 3. Loans & Lending
    "Getting a loan": "Loans & Lending",
    "Getting a loan or lease": "Loans & Lending",
    "Getting the loan": "Loans & Lending",
    "Getting a line of credit": "Loans & Lending",
    "Received a loan you didn't apply for": "Loans & Lending",
    "Was approved for a loan, but didn't receive the money": "Loans & Lending",
    "Getting a credit card": "Credit Card Issues",
    "Issue where my lender is my school": "Loans & Lending",
    "Repossession": "Loans & Lending",
    "Vehicle was repossessed or sold the vehicle": "Loans & Lending",
    "Vehicle was damaged or destroyed the vehicle": "Loans & Lending",
    "Property was damaged or destroyed property": "Loans & Lending",

    # 4. Loan Repayment & Servicing
    "Dealing with your lender or servicer": "Loan Repayment & Servicing",
    "Managing the loan or lease": "Loan Repayment & Servicing",
    "Struggling to pay your loan": "Loan Repayment & Servicing",
    "Struggling to repay your loan": "Loan Repayment & Servicing",
    "Issues with repayment": "Loan Repayment & Servicing",
    "Loan payment wasn't credited to your account": "Loan Repayment & Servicing",
    "Problem with the payoff process at the end of the loan": "Loan Repayment & Servicing",
    "Problems at the end of the loan or lease": "Loan Repayment & Servicing",
    "Can't contact lender or servicer": "Loan Repayment & Servicing",

    # 5. Mortgage Issues
    "Applying for a mortgage or refinancing an existing mortgage": "Mortgage Issues",
    "Closing on a mortgage": "Mortgage Issues",
    "Struggling to pay mortgage": "Mortgage Issues",

    # 6. Credit Card Issues
    "Trouble using your card": "Credit Card Issues",
    "Trouble using the card": "Credit Card Issues",
    "Problem getting a card or closing an account": "Credit Card Issues",
    "Credit limit changed": "Credit Card Issues",
    "Problem with cash advance": "Credit Card Issues",

    # 7. Bank Account & Deposits
    "Managing an account": "Bank Account & Deposits",
    "Opening an account": "Bank Account & Deposits",
    "Closing an account": "Bank Account & Deposits",
    "Closing your account": "Bank Account & Deposits",
    "Managing, opening, or closing your mobile wallet account": "Bank Account & Deposits",
    "Overdraft, savings, or rewards features": "Bank Account & Deposits",
    "Problem with overdraft": "Bank Account & Deposits",
    "Problem caused by your funds being low": "Bank Account & Deposits",
    "Can't stop withdrawals from your bank account": "Bank Account & Deposits",
    "Money was not available when promised": "Bank Account & Deposits",
    "Problem adding money": "Bank Account & Deposits",
    "Trouble accessing funds in your mobile or digital wallet": "Bank Account & Deposits",
    "Lost or stolen check": "Bank Account & Deposits",
    "Lost or stolen money order": "Bank Account & Deposits",

    # 8. Fraud & Identity Theft
    "Fraud or scam": "Fraud & Identity Theft",
    "Unauthorized transactions or other transaction problem": "Fraud & Identity Theft",
    "Unauthorized withdrawals or charges": "Fraud & Identity Theft",

    # 9. Payments, Fees & Transactions
    "Problem with a purchase shown on your statement": "Payments, Fees & Transactions",
    "Problem with a purchase or transfer": "Payments, Fees & Transactions",
    "Problem with a lender or other company charging your account": "Payments, Fees & Transactions",
    "Problem when making payments": "Payments, Fees & Transactions",
    "Trouble during payment process": "Payments, Fees & Transactions",
    "Wrong amount charged or received": "Payments, Fees & Transactions",
    "Money was taken from your bank account on the wrong day or for the wrong amount": "Payments, Fees & Transactions",
    "Charged fees or interest you didn't expect": "Payments, Fees & Transactions",
    "Charged upfront or unexpected fees": "Payments, Fees & Transactions",
    "Unexpected fees": "Payments, Fees & Transactions",
    "Unexpected or other fees": "Payments, Fees & Transactions",
    "Excessive fees": "Payments, Fees & Transactions",
    "Fees or interest": "Payments, Fees & Transactions",
    "Incorrect exchange rate": "Payments, Fees & Transactions",

    # 10. Customer Service & Other Issues
    "Advertising": "Customer Service & Other Issues",
    "Advertising and marketing, including promotional offers": "Customer Service & Other Issues",
    "Confusing or misleading advertising or marketing": "Customer Service & Other Issues",
    "Confusing or missing disclosures": "Customer Service & Other Issues",
    "Electronic communications": "Customer Service & Other Issues",
    "Didn't provide services promised": "Customer Service & Other Issues",
    "Other features, terms, or problems": "Customer Service & Other Issues",
    "Other service problem": "Customer Service & Other Issues",
    "Other transaction problem": "Customer Service & Other Issues",
    "Problem with a company's investigation into an existing issue": "Customer Service & Other Issues",
    "Problem with a company's investigation into an existing problem": "Customer Service & Other Issues",
    "Problem with additional add-on products or services": "Customer Service & Other Issues",
    "Problem with customer service": "Customer Service & Other Issues",
    "Struggling to pay your bill": "Customer Service & Other Issues",
    "Problems receiving the advance": "Customer Service & Other Issues"
}

X = df['consumer_complaint_narrative']
y = df['issue'].map(issue_mapping)

# Remove missing labels and empty complaint narratives
valid = (
    X.notna() &
    y.notna() &
    X.astype(str).str.strip().ne("")
)

X = X[valid].astype(str)
y = y[valid]

print("\nClass Distribution:")
print(y.value_counts())

print("\nTotal Records:", len(X))
print("Total Classes:", y.nunique())


# 5. NLTK PREPROCESSING

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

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
    return [preprocess_text(text) for text in texts]


print("\nText preprocessing function created.")


# 6. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# 7. DEFINE FOUR ML MODELS

models = {

    "Logistic Regression": LogisticRegression(
        class_weight='balanced',
        max_iter=1000
    ),

    "Linear SVM": LinearSVC(
        class_weight='balanced'
    ),

    "Naive Bayes": MultinomialNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
}


# 8. MODEL COMPARISON

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([

        ("preprocessing", FunctionTransformer(
            preprocess_batch,
            validate=False
        )),

        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),

        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average='macro'
    )

    results.append({

        "Model": name,
        "Accuracy": accuracy * 100,
        "Macro F1": macro_f1
    })

    print("Accuracy:", round(accuracy * 100, 2))
    print("Macro F1:", round(macro_f1, 4))


# 9. MODEL COMPARISON TABLE

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='Macro F1',
    ascending=False
)

print("\nMODEL COMPARISON RESULTS")
print(results_df.to_string(index=False))


# 10. GRID SEARCH ONLY ON LINEAR SVM

print("\nStarting GridSearchCV for Linear SVM...")

svm_pipeline = Pipeline([

    ("preprocessing", FunctionTransformer(
        preprocess_batch,
        validate=False
    )),

    ("tfidf", TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )),

    ("classifier", LinearSVC())
])


# Hyperparameter tuning
param_grid = {

    "classifier__C": [0.01, 0.1, 0.5, 1.0, 2.0],

    "classifier__class_weight": [
        None,
        "balanced"
    ]
}


grid_search = GridSearchCV(

    estimator=svm_pipeline,

    param_grid=param_grid,

    scoring='f1_macro',

    cv=3,

    n_jobs=-1,

    verbose=2
)


grid_search.fit(X_train, y_train)


# 11. BEST TUNED MODEL

best_model = grid_search.best_estimator_

print("\nBEST MODEL: Linear SVM")

print("Best Hyperparameters:")
print(grid_search.best_params_)

print("\nBest CV Macro F1:")
print(grid_search.best_score_)


# 12. FINAL MODEL EVALUATION

y_pred = best_model.predict(X_test)

final_accuracy = accuracy_score(y_test, y_pred)

final_macro_f1 = f1_score(
    y_test,
    y_pred,
    average='macro'
)

print("\nFINAL TEST RESULTS")

print("Accuracy:", round(final_accuracy * 100, 2), "%")

print("Macro F1:", round(final_macro_f1, 4))

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# 13. CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=best_model.classes_
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=best_model.classes_,
    yticklabels=best_model.classes_
)

plt.title("Linear SVM - Confusion Matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


# 14. SAVE COMPLETE MODEL

joblib.dump(best_model, "model.pkl")

print("\n====================================")
print("MODEL SAVED SUCCESSFULLY!")
print("File Name: model.pkl")
print("Algorithm: Linear SVM")
print("====================================")
