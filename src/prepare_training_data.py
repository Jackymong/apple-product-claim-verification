
import pandas as pd
from pathlib import Path

# -----------------------------------------
# 1. File paths
# -----------------------------------------

INPUT_FILE = "data/processed/annotated_candidate_pairs.csv"

OUTPUT_CSV = "data/processed/training_dataset.csv"
OUTPUT_EXCEL = "data/processed/training_dataset.xlsx"

# -----------------------------------------
# 2. Load validated annotations
# -----------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Original rows:", len(df))

# -----------------------------------------
# 3. Clean column names and labels
# -----------------------------------------

df.columns = df.columns.str.strip()

df["relationship_label"] = (
    df["relationship_label"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# -----------------------------------------
# 4. Keep only the four valid labels
# -----------------------------------------

valid_labels = [
    "supports",
    "contradicts",
    "neutral",
    "additional_information"
]

df = df[
    df["relationship_label"].isin(valid_labels)
].copy()

# -----------------------------------------
# 5. Remove rows with missing text
# -----------------------------------------

df["promise_text"] = df["promise_text"].fillna("").str.strip()
df["review_text"] = df["review_text"].fillna("").str.strip()

df = df[
    (df["promise_text"] != "") &
    (df["review_text"] != "")
].copy()

# -----------------------------------------
# 6. Remove duplicate pairs
# -----------------------------------------

df = df.drop_duplicates(
    subset=["promise_id", "review_id"]
)

# -----------------------------------------
# 7. Select useful columns
# -----------------------------------------

columns_to_keep = [
    "candidate_id",
    "review_id",
    "promise_id",	
    "product_model",	
    "feature_category",	
    "promise_text",	
    "review_title",	
    "review_text",
    "rating",	
    "review_date",
    "source_url",	
    "relationship_label",
]

# Keep only columns that actually exist
columns_to_keep = [
    col for col in columns_to_keep
    if col in df.columns
]

training_data = df[columns_to_keep].copy()

# -----------------------------------------
# 8. Show label distribution
# -----------------------------------------

print("\nLabel distribution:")

print(
    training_data["relationship_label"]
    .value_counts()
)

print("\nLabel percentages:")

print(
    training_data["relationship_label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# -----------------------------------------
# 9. Save prepared dataset
# -----------------------------------------

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

training_data.to_csv(
    OUTPUT_CSV,
    index=False
)

training_data.to_excel(
    OUTPUT_EXCEL,
    index=False
)

print("\nTraining dataset prepared!")
print("Total training rows:", len(training_data))
print("CSV saved:", OUTPUT_CSV)
print("Excel saved:", OUTPUT_EXCEL)
