
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# -----------------------------------------
# 1. File paths
# -----------------------------------------

INPUT_FILE = "data/processed/training_dataset.csv"

TRAIN_FILE = "data/processed/train_dataset.csv"
TEST_FILE = "data/processed/test_dataset.csv"

# -----------------------------------------
# 2. Load prepared dataset
# -----------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Total dataset rows:", len(df))

# -----------------------------------------
# 3. Check required columns
# -----------------------------------------

required_columns = [
    "promise_text",
    "review_text",
    "relationship_label",
    "review_id"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

if df["review_id"].isna().any():
    raise ValueError(
        "Missing review_id values. Fix them before splitting."
    )

# -----------------------------------------
# 4. Group reviews
# -----------------------------------------

groups = df["review_id"]

# -----------------------------------------
# 5. Split dataset: 80% train, 20% test
# -----------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(df, groups=groups)
)

train_data = df.iloc[train_indices].copy()
test_data = df.iloc[test_indices].copy()

# -----------------------------------------
# 6. Check data leakage
# -----------------------------------------

train_reviews = set(train_data["review_id"])
test_reviews = set(test_data["review_id"])

overlap = train_reviews.intersection(test_reviews)

print("\nReview ID overlap:", len(overlap))

assert len(overlap) == 0, "Data leakage detected!"

# -----------------------------------------
# 7. Save datasets
# -----------------------------------------

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

train_data.to_csv(TRAIN_FILE, index=False)
test_data.to_csv(TEST_FILE, index=False)

# -----------------------------------------
# 8. Display results
# -----------------------------------------

print("\nDataset splitting completed!")

print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))

print(
    "Training percentage:",
    round(len(train_data) / len(df) * 100, 2),
    "%"
)

print(
    "Testing percentage:",
    round(len(test_data) / len(df) * 100, 2),
    "%"
)

print("\nTraining label distribution:")
print(train_data["relationship_label"].value_counts())

print("\nTesting label distribution:")
print(test_data["relationship_label"].value_counts())

print("\nUnique training reviews:", train_data["review_id"].nunique())
print("Unique testing reviews:", test_data["review_id"].nunique())

print("\nSaved files:")
print(TRAIN_FILE)
print(TEST_FILE)
