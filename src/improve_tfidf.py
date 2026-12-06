
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load datasets
train_df = pd.read_csv("data/processed/train_dataset.csv")
test_df = pd.read_csv("data/processed/test_dataset.csv")

# 2. Prepare text pairs
X_train = (
    train_df["promise_text"].fillna("")
    + " [SEP] "
    + train_df["review_text"].fillna("")
)

X_test = (
    test_df["promise_text"].fillna("")
    + " [SEP] "
    + test_df["review_text"].fillna("")
)

y_train = train_df["relationship_label"]
y_test = test_df["relationship_label"]

# 3. Define labels
labels = [
    "additional_information",
    "contradicts",
    "neutral",
    "supports"
]

# 4. Create pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=2000))
])

# 5. Parameters to test
parameters = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [2, 3],
    "tfidf__max_features": [20000, 40000],
    "tfidf__stop_words": [None],
    "classifier__C": [0.1, 0.5, 1, 2, 5],
    "classifier__class_weight": [None, "balanced"]
}

# 6. Cross-validation without review leakage
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    pipeline,
    parameters,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

# 7. Train and find the best parameters
print("Searching for the best TF-IDF model...")

search.fit(
    X_train,
    y_train,
    groups=train_df["review_id"]
)

best_model = search.best_estimator_

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation macro F1:")
print(search.best_score_)

# 8. Evaluate on the untouched test dataset
predictions = best_model.predict(X_test)

print("\nTest accuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=labels,
    zero_division=0
))

print("\nConfusion matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=labels
))

# 9. Save improved model
joblib.dump(
    best_model,
    "models/improved_tfidf_model.pkl"
)

print("\nImproved model saved successfully!")
