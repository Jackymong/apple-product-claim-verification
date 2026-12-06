import pandas as pd
import os

PROMISES_FILE = "data/raw/promises.xlsx"
REVIEWS_FILE = "data/raw/reviews.xlsx"

OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

promises_raw = pd.read_excel(
    PROMISES_FILE,
    sheet_name="Sheet1"
)

reviews_raw = pd.read_excel(
    REVIEWS_FILE,
    sheet_name="Sheet1"
)

print("Original dataset information")

print("Promises:", promises_raw.shape)
print("Reviews:", reviews_raw.shape)

# ==========================================
# 3. CLEAN OFFICIAL PROMISES
# ==========================================

promises = promises_raw.copy()

# Step 1: Remove unnecessary spaces
for col in [
    "product_model",
    "feature_category",
    "promise_text",
    "source_url"
]:
    promises[col] = promises[col].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )

# Step 2: Remove rows with missing essential information
promises = promises.dropna(
    subset=[
        "product_model",
        "feature_category",
        "promise_text"
    ]
).copy()

# Step 3: Remove rows containing empty essential text
for col in [
    "product_model",
    "feature_category",
    "promise_text"
]:
    promises = promises[
        promises[col].astype(str).str.strip().ne("")
    ]

# Step 4: Remove exact duplicate rows
promises = promises.drop_duplicates()

# Step 5: Create unique promise IDs
promises = promises.reset_index(drop=True)

promises.insert(
    0,
    "promise_id",
    [f"P{i:05d}" for i in range(1, len(promises) + 1)]
)

# ==========================================
# 4. CLEAN CUSTOMER REVIEWS
# ==========================================

reviews = reviews_raw.copy()


# Step 1: Remove unnecessary spaces from text columns
for col in reviews.select_dtypes(include=["object"]).columns:

    reviews[col] = reviews[col].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )


# Step 2: Remove rows with missing essential information
reviews = reviews.dropna(
    subset=[
        "product_title",
        "review_text"
    ]
).copy()


# Step 3: Remove rows with empty product titles or reviews
reviews = reviews[
    reviews["product_title"].astype(str).str.strip().ne("") &
    reviews["review_text"].astype(str).str.strip().ne("")
].copy()


# Step 4: Convert review dates into datetime format
reviews["review_date"] = pd.to_datetime(
    reviews["review_date"],
    errors="coerce"
)


# Step 5: Convert ratings into numeric format
reviews["rating"] = pd.to_numeric(
    reviews["rating"],
    errors="coerce"
)


# Step 6: Remove exact duplicate rows
reviews = reviews.drop_duplicates()


# Step 7: Create unique review IDs
reviews = reviews.reset_index(drop=True)

reviews.insert(
    0,
    "review_id",
    [f"R{i:05d}" for i in range(1, len(reviews) + 1)]
)


# ==========================================
# 5. SAVE CLEANED DATASETS
# ==========================================

# Save official promises
promises.to_csv(
    f"{OUTPUT_DIR}/clean_promises.csv",
    index=False
)

promises.to_excel(
    f"{OUTPUT_DIR}/clean_promises.xlsx",
    index=False
)


# Save customer reviews
reviews.to_csv(
    f"{OUTPUT_DIR}/clean_reviews.csv",
    index=False
)

reviews.to_excel(
    f"{OUTPUT_DIR}/clean_reviews.xlsx",
    index=False
)


# ==========================================
# 6. CREATE CLEANING SUMMARY
# ==========================================

summary = pd.DataFrame([
    {
        "Dataset": "Official promises",
        "Original rows": len(promises_raw),
        "Cleaned rows": len(promises),
        "Rows removed": len(promises_raw) - len(promises)
    },
    {
        "Dataset": "Customer reviews",
        "Original rows": len(reviews_raw),
        "Cleaned rows": len(reviews),
        "Rows removed": len(reviews_raw) - len(reviews)
    }
])


summary.to_excel(
    f"{OUTPUT_DIR}/cleaning_summary.xlsx",
    index=False
)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n===================================")
print("DATA CLEANING COMPLETED")
print("===================================")

print("\nCleaning summary:")
print(summary.to_string(index=False))

print("\nPromises missing values:")
print(promises.isnull().sum())

print("\nReviews missing values:")
print(reviews.isnull().sum())

print("\nUnique promise product models:",
      promises["product_model"].nunique())

print("Unique review product titles:",
      reviews["product_title"].nunique())

print("\nAll cleaned files saved in:", OUTPUT_DIR)