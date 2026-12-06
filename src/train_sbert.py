
import pandas as pd
import numpy as np
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load training and testing datasets
train_df = pd.read_csv("data/processed/train_dataset.csv")
test_df = pd.read_csv("data/processed/test_dataset.csv")

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))

# 2. Prepare promise-review text pairs
X_train = (
    "Promise: " + train_df["promise_text"].fillna("") +
    " Review: " + train_df["review_text"].fillna("")
).tolist()

X_test = (
    "Promise: " + test_df["promise_text"].fillna("") +
    " Review: " + test_df["review_text"].fillna("")
).tolist()

y_train = train_df["relationship_label"]
y_test = test_df["relationship_label"]

# 3. Load Sentence-BERT
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading Sentence-BERT model...")
encoder = SentenceTransformer(MODEL_NAME)

# 4. Convert text into numerical embeddings
print("\nCreating training embeddings...")
X_train_embeddings = encoder.encode(
    X_train,
    show_progress_bar=True,
    batch_size=32
)

print("\nCreating testing embeddings...")
X_test_embeddings = encoder.encode(
    X_test,
    show_progress_bar=True,
    batch_size=32
)

# 5. Train Logistic Regression
print("\nTraining Sentence-BERT + Logistic Regression...")

classifier = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

classifier.fit(X_train_embeddings, y_train)

print("Training completed!")

# 6. Evaluate the model
y_pred = classifier.predict(X_test_embeddings)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 7. Confusion matrix
labels = [
    "supports",
    "contradicts",
    "neutral",
    "additional_information"
]

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=labels))

# 8. Save the trained classifier
joblib.dump(
    {
        "classifier": classifier,
        "model_name": MODEL_NAME
    },
    "models/sbert_logistic_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/sbert_logistic_model.pkl")
