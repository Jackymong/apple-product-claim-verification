
import pandas as pd
import joblib

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -----------------------------------------
# 1. File paths
# -----------------------------------------

TRAIN_FILE = "data/processed/train_dataset.csv"
TEST_FILE = "data/processed/test_dataset.csv"

MODEL_FILE = "models/tfidf_logistic_model.pkl"

# -----------------------------------------
# 2. Load datasets
# -----------------------------------------

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))

# -----------------------------------------
# 3. Prepare text input
# -----------------------------------------

def combine_text(df):
    return (
        df["promise_text"].fillna("").astype(str)
        + " "
        + df["review_text"].fillna("").astype(str)
    )

X_train = combine_text(train_data)
X_test = combine_text(test_data)

y_train = train_data["relationship_label"]
y_test = test_data["relationship_label"]

print("\nTraining labels:")
print(y_train.value_counts())

# -----------------------------------------
# 4. Build TF-IDF + Logistic Regression
# -----------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

# -----------------------------------------
# 5. Train the model
# -----------------------------------------

print("\nTraining TF-IDF + Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")

# -----------------------------------------
# 6. Predict test data
# -----------------------------------------

predictions = model.predict(X_test)

# -----------------------------------------
# 7. Evaluate the model
# -----------------------------------------

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

labels = [
    "supports",
    "contradicts",
    "neutral",
    "additional_information"
]

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )
)

# -----------------------------------------
# 8. Save trained model
# -----------------------------------------

Path("models").mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_FILE)

print("\nModel saved successfully!")
print("Location:", MODEL_FILE)
