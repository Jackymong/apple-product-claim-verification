
import pandas as pd
import re
from pathlib import Path

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

PROMISES_FILE = "data/processed/clean_promises.csv"
REVIEWS_FILE = "data/processed/clean_reviews.csv"

OUTPUT_FILE = "data/processed/candidate_pairs.csv"


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

promises = pd.read_csv(PROMISES_FILE)
reviews = pd.read_csv(REVIEWS_FILE)

print("Promises:", len(promises))
print("Reviews:", len(reviews))


# --------------------------------------------------
# 3. Normalize text
# --------------------------------------------------

def normalize_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 4. Detect feature groups
# --------------------------------------------------

FEATURE_KEYWORDS = {
    "battery": [
        "battery", "charging", "charge",
        "power", "playback"
    ],

    "audio": [
        "audio", "sound", "speaker",
        "microphone", "music", "volume"
    ],

    "display": [
        "display", "screen", "brightness",
        "resolution", "oled", "retina"
    ],

    "camera": [
        "camera", "photo", "video",
        "selfie", "zoom"
    ],

    "performance": [
        "performance", "processor", "chip",
        "speed", "cpu", "gpu"
    ],

    "design": [
        "design", "weight", "material",
        "titanium", "aluminum", "size"
    ],

    "connectivity": [
        "wifi", "wi-fi", "bluetooth",
        "cellular", "network", "5g"
    ],

    "durability": [
        "water", "dust", "durability",
        "scratch", "resistant"
    ]
}


def detect_features(text):
    text = normalize_text(text)
    found_features = set()

    for feature, keywords in FEATURE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                found_features.add(feature)
                break

    return found_features


# --------------------------------------------------
# 5. Match product models
# --------------------------------------------------

def model_matches(model, title):
    model = normalize_text(model)
    title = normalize_text(title)

    if not model or not title:
        return False

    # Match the complete normalized model phrase
    return model in title


# --------------------------------------------------
# 6. Match promises with reviews
# --------------------------------------------------

candidate_pairs = []

for _, promise in promises.iterrows():

    promise_model = promise["product_model"]
    promise_text = promise["promise_text"]
    promise_category = promise["feature_category"]

    promise_features = detect_features(
        str(promise_category) + " " + str(promise_text)
    )

    for _, review in reviews.iterrows():

        review_title = review["review_title"]
        review_text = review["review_text"]

        # Check product model
        if not model_matches(promise_model, review_title):
            continue

        review_features = detect_features(
            str(review_title) + " " + str(review_text)
        )

        # Check overlapping feature groups
        common_features = (
            promise_features.intersection(review_features)
        )

        if common_features:

            candidate_pairs.append({
                "promise_id": promise.get("promise_id"),
                "review_id": review.get("review_id"),
                "product_model": promise_model,
                "feature_category": promise_category,
                "promise_text": promise_text,
                "review_title": review_title,
                "review_text": review_text,
                "review_date": review.get("review_date"),
                "rating": review.get("rating"),
                "color": review.get("color"),
                "storage": review.get("storage"),
                "matched_features": ", ".join(
                    sorted(common_features)
                ),
                "relationship_label": ""
            })

# --------------------------------------------------
# 7. Save candidate pairs
# --------------------------------------------------

result = pd.DataFrame(candidate_pairs)

Path(OUTPUT_FILE).parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(OUTPUT_FILE, index=False)

print("\nCandidate matching completed!")
print("Candidate pairs:", len(result))
print("Saved to:", OUTPUT_FILE)
