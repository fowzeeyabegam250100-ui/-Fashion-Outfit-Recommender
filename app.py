"""
app.py
Streamlit web application for the Fashion Outfit Recommender.
Uses content-based filtering (TF-IDF + cosine similarity) and rule-based
outfit completion.
"""

import os
import urllib.request
import zipfile
import streamlit as st

from outfit import build_outfit
from recommender import (
    compute_average_precision_at_k,
    compute_item_precision_at_k,
    load_and_clean_data,
    recommend_similar_items,
    build_tfidf_matrix,
)

# Paths relative to this file so the app runs cleanly from the project root.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "styles.csv")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/paramaggarwal/fashion-product-images-small"
)


def ensure_dataset() -> None:
    """
    Download and extract the Kaggle dataset if data/styles.csv or data/images/
    is missing (for example, on a fresh Streamlit Community Cloud deployment).
    Skips the duplicate 'myntradataset/' folder inside the archive to save space.
    """
    if os.path.exists(CSV_PATH) and os.path.isdir(IMAGES_DIR):
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "archive.zip")

    with st.spinner("First-time setup: downloading Fashion Product Images dataset (~565 MB)..."):
        urllib.request.urlretrieve(KAGGLE_DATASET_URL, zip_path)

    with st.spinner("Extracting styles.csv and images..."):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member == "styles.csv" or member.startswith("images/"):
                    zf.extract(member, DATA_DIR)

    if os.path.exists(zip_path):
        os.remove(zip_path)

st.set_page_config(
    page_title="Fashion Outfit Recommender",
    page_icon="👕",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading dataset and building TF-IDF vectors...")
def load_resources():
    """Load cleaned dataset, fit TF-IDF matrix, and compute sample Precision@5."""
    df = load_and_clean_data(CSV_PATH, IMAGES_DIR)
    df["display_label"] = (
        df["productDisplayName"]
        + " ("
        + df["articleType"]
        + ", "
        + df["baseColour"]
        + ") [#"
        + df["id"].astype(str)
        + "]"
    )
    _, tfidf_matrix = build_tfidf_matrix(df)
    avg_p5, sample_n = compute_average_precision_at_k(df, tfidf_matrix, k=5, sample_size=200)
    return df, tfidf_matrix, avg_p5, sample_n


def main():
    st.title("Fashion Outfit Recommender")
    st.caption("Content-Based Filtering with TF-IDF, Cosine Similarity, and Rule-Based Outfit Matching")

    ensure_dataset()
    if not os.path.exists(CSV_PATH) or not os.path.isdir(IMAGES_DIR):
        st.error("Dataset not found. Make sure `data/styles.csv` and `data/images/` exist.")
        st.stop()

    df, tfidf_matrix, avg_p5, sample_n = load_resources()

    # ---------------- Sidebar Filters ----------------
    st.sidebar.header("Filter Products")

    gender_options = ["All"] + sorted(df["gender"].unique().tolist())
    selected_gender = st.sidebar.selectbox("Gender", gender_options)

    category_options = ["All"] + sorted(df["subCategory"].unique().tolist())
    selected_category = st.sidebar.selectbox("Category", category_options)

    colour_options = ["All"] + sorted(df["baseColour"].unique().tolist())
    selected_colour = st.sidebar.selectbox("Colour", colour_options)

    # Apply the chosen filters to narrow down the product dropdown.
    filtered_df = df
    if selected_gender != "All":
        filtered_df = filtered_df[filtered_df["gender"] == selected_gender]
    if selected_category != "All":
        filtered_df = filtered_df[filtered_df["subCategory"] == selected_category]
    if selected_colour != "All":
        filtered_df = filtered_df[filtered_df["baseColour"] == selected_colour]

    st.sidebar.markdown(f"**Matching items:** {len(filtered_df):,} / {len(df):,}")

    # ---------------- Evaluation Metric Sidebar Box ----------------
    st.sidebar.divider()
    st.sidebar.subheader("Evaluation (Precision@5)")
    st.sidebar.metric("Sample Avg Precision@5", f"{avg_p5:.2f}", help=f"Tested on {sample_n} random items")

    if filtered_df.empty:
        st.warning("No items match the selected Gender, Category, and Colour filters. Try relaxing one filter.")
        st.stop()

    # ---------------- Product Selection Dropdown ----------------
    # Build dropdown mapping from filtered row index to display label.
    filtered_indices = filtered_df.index.tolist()
    labels = filtered_df["display_label"].to_dict()

    selected_index = st.selectbox(
        "Select a clothing item",
        options=filtered_indices,
        format_func=lambda idx: labels[idx],
    )
    selected_row = df.loc[selected_index]

    # Show item-level Precision@5 in sidebar too.
    item_p5 = compute_item_precision_at_k(df, tfidf_matrix, int(selected_index), k=5)
    st.sidebar.metric("Selected Item Precision@5", f"{item_p5:.2f}")
    st.sidebar.caption(
        "Note: Precision@5 measures how many of the top 5 similar items share the same "
        "article type. It is only a rough measure because `articleType` is also a TF-IDF input."
    )

    # ---------------- Selected Item Card ----------------
    st.subheader("Selected Item")
    img_col, info_col = st.columns([1, 2])
    with img_col:
        st.image(selected_row["image_path"], width=230)
    with info_col:
        st.markdown(f"### {selected_row['productDisplayName']}")
        st.write(f"**Product ID:** {selected_row['id']}")
        st.write(f"**Gender:** {selected_row['gender']}")
        st.write(
            f"**Category:** {selected_row['masterCategory']} → {selected_row['subCategory']} ({selected_row['articleType']})"
        )
        st.write(f"**Colour:** {selected_row['baseColour']}")
        st.write(f"**Season:** {selected_row['season']}  |  **Occasion:** {selected_row['usage']}")

    st.divider()

    # ---------------- Similar Items Section ----------------
    st.subheader("Similar Items (Top 5 via TF-IDF + Cosine Similarity)")
    similar_items = recommend_similar_items(df, tfidf_matrix, int(selected_index), top_n=5)

    sim_cols = st.columns(5)
    for col, rec in zip(sim_cols, similar_items):
        item = rec["item"]
        with col:
            st.image(item["image_path"], width=180)
            st.markdown(f"**{item['productDisplayName']}**")
            st.caption(f"{item['articleType']} • {item['baseColour']} • Score: {rec['score']:.2f}")
            st.write(rec["reason"])

    st.divider()

    # ---------------- Complete the Outfit Section ----------------
    st.subheader("Complete the Outfit")
    outfit = build_outfit(df, tfidf_matrix, int(selected_index))

    if outfit["replaces_top_and_bottom"]:
        st.info(
            "Since the selected item is a full-body outfit (Dress / Saree / Apparel Set), "
            "it replaces separate topwear and bottomwear — showing matching footwear and an accessory."
        )

    outfit_recs = outfit["recommendations"]
    if not outfit_recs:
        st.warning("Could not find matching outfit items for this selection.")
    else:
        outfit_cols = st.columns(len(outfit_recs))
        for col, rec in zip(outfit_cols, outfit_recs):
            item = rec["item"]
            with col:
                st.markdown(f"#### {rec['slot']}")
                st.image(item["image_path"], width=200)
                st.markdown(f"**{item['productDisplayName']}**")
                st.caption(f"{item['articleType']} • {item['baseColour']} • {item['usage']}")
                st.write(rec["reason"])


if __name__ == "__main__":
    main()
