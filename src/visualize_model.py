
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load test data and trained model
test_df = pd.read_csv("data/processed/test_dataset.csv")
model = joblib.load("models/improved_tfidf_model.pkl")

X_test = (
    test_df["promise_text"].fillna("")
    + " [SEP] "
    + test_df["review_text"].fillna("")
)

y_test = test_df["relationship_label"]
predictions = model.predict(X_test)

labels = [
    "additional_information",
    "contradicts",
    "neutral",
    "supports"
]

# Create confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(10, 7))
disp.plot(ax=ax, cmap="Blues", xticks_rotation=30)
plt.title("TF-IDF + Logistic Regression Confusion Matrix")
plt.tight_layout()

plt.savefig("models/confusion_matrix.png", dpi=300)
plt.show()

print("Graph saved: models/confusion_matrix.png")