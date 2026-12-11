"""
recommender.py
Content-based fashion item recommender using TF-IDF and cosine similarity.
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Columns combined into a single text description for each fashion product.
TEXT_COLUMNS = [
    "productDisplayName",
    "gender",
    "articleType",
    "baseColour",
    "season",
    "usage",
]


def load_and_clean_data(csv_path: str, images_dir: str) -> pd.DataFrame:
    """
    Load styles.csv, skip malformed lines, clean missing values,
    and keep only items that have a matching .jpg file in images_dir.
    """
    # Some rows in styles.csv have unquoted commas in productDisplayName.
    # on_bad_lines="skip" safely skips those malformed rows.
    df = pd.read_csv(csv_path, on_bad_lines="skip")

    # Drop rows missing essential identifiers or product names.
    df = df.dropna(subset=["id", "productDisplayName", "articleType"]).copy()

    # Ensure id is a clean integer so it matches <id>.jpg filenames.
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["id"]).copy()
    df["id"] = df["id"].astype(int)

    # Read available image filenames once into a set for fast lookup.
    available_images = set(os.listdir(images_dir)) if os.path.isdir(images_dir) else set()

    # Keep only rows that have an actual image file on disk.
    df["image_filename"] = df["id"].astype(str) + ".jpg"
    df = df[df["image_filename"].isin(available_images)].copy()
    df["image_path"] = df["image_filename"].apply(lambda name: os.path.join(images_dir, name))
    df = df.drop(columns=["image_filename"])

    # Clean text columns and replace empty/missing values with "Unknown".
    clean_cols = [
        "gender",
        "masterCategory",
        "subCategory",
        "articleType",
        "baseColour",
        "season",
        "usage",
        "productDisplayName",
    ]
    for col in clean_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()
            df.loc[df[col].isin(["", "NA", "nan", "None"]), col] = "Unknown"

    # Drop rows whose productDisplayName ended up blank after stripping.
    df = df[df["productDisplayName"] != "Unknown"].copy()

    # Combine key attributes into one text field per item (skip "Unknown" tokens).
    def combine_fields(row: pd.Series) -> str:
        parts = [str(row[col]) for col in TEXT_COLUMNS if row[col] != "Unknown"]
        return " ".join(parts)

    df["combined_text"] = df.apply(combine_fields, axis=1)

    # Reset index so DataFrame row positions align 1:1 with the TF-IDF matrix rows.
    df = df.reset_index(drop=True)
    return df


def build_tfidf_matrix(df: pd.DataFrame):
    """
    Convert each product's combined text field into TF-IDF feature vectors.
    Returns (vectorizer, tfidf_matrix).
    """
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["combined_text"])
    return vectorizer, tfidf_matrix


def _build_similarity_reason(source_row: pd.Series, rec_row: pd.Series, score: float) -> str:
    """Create a short, human-readable explanation for why an item was recommended."""
    matches = []
    if rec_row["articleType"] == source_row["articleType"]:
        matches.append(f"same type ({rec_row['articleType']})")
    elif rec_row["subCategory"] == source_row["subCategory"]:
        matches.append(f"same category ({rec_row['subCategory']})")

    if rec_row["baseColour"] == source_row["baseColour"] and rec_row["baseColour"] != "Unknown":
        matches.append(f"matching {rec_row['baseColour']} colour")

    if rec_row["gender"] == source_row["gender"]:
        matches.append(f"for {rec_row['gender']}")

    if rec_row["usage"] == source_row["usage"] and rec_row["usage"] != "Unknown":
        matches.append(f"{rec_row['usage']} occasion")

    if rec_row["season"] == source_row["season"] and rec_row["season"] != "Unknown":
        matches.append(f"{rec_row['season']} season")

    if matches:
        summary = ", ".join(matches[:3]).capitalize()
        return f"{summary} (similarity: {score:.2f})."
    return f"Similar product description and style keywords (similarity: {score:.2f})."


def recommend_similar_items(
    df: pd.DataFrame,
    tfidf_matrix,
    item_index: int,
    top_n: int = 5,
) -> list[dict]:
    """
    Compute cosine similarity between the selected item and all items,
    then return the top_n most similar items (excluding the item itself).
    """
    # Calculate cosine similarity for just the selected row (fast & low memory).
    scores = cosine_similarity(tfidf_matrix[item_index], tfidf_matrix).flatten()

    # Exclude the selected item from its own recommendations.
    scores[item_index] = -1.0

    # Get indices of the top_n highest similarity scores.
    top_indices = np.argsort(scores)[::-1][:top_n]

    source_row = df.iloc[item_index]
    recommendations = []
    for idx in top_indices:
        rec_row = df.iloc[int(idx)]
        score = float(scores[idx])
        recommendations.append(
            {
                "index": int(idx),
                "item": rec_row,
                "score": score,
                "reason": _build_similarity_reason(source_row, rec_row, score),
            }
        )
    return recommendations


def compute_item_precision_at_k(
    df: pd.DataFrame,
    tfidf_matrix,
    item_index: int,
    k: int = 5,
) -> float:
    """
    Compute Precision@k for a single item based on matching articleType.
    """
    recs = recommend_similar_items(df, tfidf_matrix, item_index, top_n=k)
    if not recs:
        return 0.0
    target_type = df.iloc[item_index]["articleType"]
    hits = sum(1 for rec in recs if rec["item"]["articleType"] == target_type)
    return hits / len(recs)


def compute_average_precision_at_k(
    df: pd.DataFrame,
    tfidf_matrix,
    k: int = 5,
    sample_size: int = 200,
    random_state: int = 42,
) -> tuple[float, int]:
    """
    Compute average Precision@k across a fixed random sample of items.
    Returns (average_precision, actual_sample_size).
    """
    n = min(sample_size, len(df))
    if n == 0:
        return 0.0, 0

    rng = np.random.default_rng(random_state)
    sampled_indices = rng.choice(len(df), size=n, replace=False)

    # Batch cosine similarity for sampled rows in one matrix multiplication.
    sim_matrix = cosine_similarity(tfidf_matrix[sampled_indices], tfidf_matrix)
    article_types = df["articleType"].to_numpy()

    precisions = []
    for row_pos, item_idx in enumerate(sampled_indices):
        row_scores = sim_matrix[row_pos]
        row_scores[item_idx] = -1.0
        top_k_idx = np.argsort(row_scores)[::-1][:k]
        target_type = article_types[item_idx]
        hits = np.sum(article_types[top_k_idx] == target_type)
        precisions.append(hits / k)

    return float(np.mean(precisions)), n
