"""
outfit.py
Rule-based outfit builder that completes a selected clothing item with
matching topwear, bottomwear, footwear, and one accessory.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Subcategories/article types treated as full-body outfits (replacing top + bottom).
DRESS_SUBCATEGORIES = {"Dress", "Saree", "Apparel Set"}
DRESS_ARTICLE_TYPES = {"Dresses", "Jumpsuit", "Sarees", "Kurta Sets", "Clothing Set"}

# Wearable outfit accessory subcategories (excludes items like water bottles).
ACCESSORY_SUBCATEGORIES = {
    "Watches",
    "Bags",
    "Eyewear",
    "Belts",
    "Jewellery",
    "Wallets",
    "Ties",
    "Scarves",
    "Headwear",
}

# Neutral colours that pair cleanly with almost any colour.
NEUTRAL_COLOURS = {
    "Black",
    "White",
    "Grey",
    "Navy Blue",
    "Beige",
    "Cream",
    "Off White",
    "Charcoal",
    "Brown",
    "Silver",
    "Gold",
    "Steel",
    "Tan",
    "Khaki",
}

# Simple colour harmony lookup table for non-neutral and classic pairings.
COLOUR_HARMONY = {
    "Blue": {"White", "Black", "Grey", "Beige", "Brown", "Cream", "Navy Blue", "Tan"},
    "Navy Blue": {"White", "Beige", "Cream", "Grey", "Brown", "Black", "Pink", "Yellow", "Red"},
    "Red": {"Black", "White", "Navy Blue", "Beige", "Grey", "Blue", "Gold"},
    "Maroon": {"Black", "White", "Beige", "Cream", "Gold", "Navy Blue", "Grey"},
    "Pink": {"White", "Black", "Navy Blue", "Grey", "Beige", "Silver", "Blue"},
    "Green": {"White", "Black", "Beige", "Brown", "Cream", "Navy Blue", "Khaki"},
    "Olive": {"Black", "White", "Beige", "Brown", "Cream", "Khaki", "Navy Blue"},
    "Yellow": {"Navy Blue", "Blue", "Black", "White", "Grey", "Brown", "Beige"},
    "Orange": {"Navy Blue", "Blue", "Black", "White", "Beige", "Brown", "Cream"},
    "Purple": {"White", "Black", "Grey", "Silver", "Beige", "Cream"},
    "Lavender": {"White", "Black", "Grey", "Silver", "Navy Blue", "Beige"},
    "Peach": {"White", "Beige", "Cream", "Navy Blue", "Brown", "Gold"},
    "Teal": {"White", "Black", "Beige", "Cream", "Brown", "Gold"},
    "Mustard": {"Navy Blue", "Black", "White", "Brown", "Beige", "Olive"},
    "Multi": {"Black", "White", "Beige", "Navy Blue", "Grey"},
}

# Compatible occasions when an exact usage match is unavailable.
COMPATIBLE_USAGE = {
    "Casual": {"Smart Casual", "Travel"},
    "Smart Casual": {"Casual", "Formal"},
    "Formal": {"Smart Casual", "Party"},
    "Party": {"Formal", "Smart Casual", "Ethnic"},
    "Ethnic": {"Party", "Casual"},
    "Sports": {"Casual"},
    "Travel": {"Casual"},
}

SLOT_LABELS = {
    "topwear": "Topwear",
    "bottomwear": "Bottomwear",
    "footwear": "Footwear",
    "accessory": "Accessory",
}


def get_item_slot(row: pd.Series) -> str:
    """Determine which outfit slot a product belongs to."""
    sub_cat = row.get("subCategory", "")
    master_cat = row.get("masterCategory", "")
    article_type = row.get("articleType", "")

    if sub_cat in DRESS_SUBCATEGORIES or article_type in DRESS_ARTICLE_TYPES:
        return "dress"
    if sub_cat == "Topwear":
        return "topwear"
    if sub_cat == "Bottomwear":
        return "bottomwear"
    if master_cat == "Footwear":
        return "footwear"
    if master_cat == "Accessories" and sub_cat in ACCESSORY_SUBCATEGORIES:
        return "accessory"
    return "other"


def _slot_mask(df: pd.DataFrame, slot: str) -> pd.Series:
    """Return a boolean mask selecting all products belonging to the given outfit slot."""
    if slot == "topwear":
        return df["subCategory"] == "Topwear"
    if slot == "bottomwear":
        return df["subCategory"] == "Bottomwear"
    if slot == "footwear":
        return df["masterCategory"] == "Footwear"
    if slot == "accessory":
        return (df["masterCategory"] == "Accessories") & (
            df["subCategory"].isin(ACCESSORY_SUBCATEGORIES)
        )
    return pd.Series(False, index=df.index)


def _colour_score_and_note(source_colour: str, candidate_colour: str) -> tuple[float, str]:
    """
    Apply simple colour-matching rules and return (score, short explanation).
    """
    if source_colour == "Unknown" or candidate_colour == "Unknown":
        return 0.5, "flexible colour pairing"

    # Neutral items pair effortlessly with almost anything.
    if candidate_colour in NEUTRAL_COLOURS and candidate_colour != source_colour:
        return 2.5, f"{candidate_colour} is a versatile neutral that pairs well with {source_colour}"

    if source_colour in NEUTRAL_COLOURS and candidate_colour != source_colour:
        # Check explicit harmony first, otherwise neutrals still work nicely.
        if candidate_colour in COLOUR_HARMONY.get(source_colour, set()):
            return 2.5, f"{candidate_colour} complements neutral {source_colour}"
        return 2.0, f"pairs cleanly with neutral {source_colour}"

    # Explicit colour harmony pairings.
    if candidate_colour in COLOUR_HARMONY.get(source_colour, set()):
        return 2.5, f"{candidate_colour} complements {source_colour}"

    # Same-colour monochrome pairing works well for neutrals, slightly less for brights.
    if candidate_colour == source_colour:
        if source_colour in NEUTRAL_COLOURS:
            return 1.8, f"clean monochrome {candidate_colour} look"
        return 1.0, f"tonal {candidate_colour} match"

    return 0.2, "general colour contrast"


def _compatible_genders(source_gender: str) -> tuple[set[str], set[str]]:
    """
    Return (preferred_genders, fallback_genders) for a given gender.
    """
    if source_gender == "Unisex":
        return {"Unisex"}, {"Men", "Women"}
    if source_gender in {"Men", "Women", "Boys", "Girls"}:
        return {source_gender}, {"Unisex"}
    return {source_gender, "Unisex"}, set()


def _pick_best_for_slot(
    df: pd.DataFrame,
    tfidf_matrix,
    item_index: int,
    source_row: pd.Series,
    slot: str,
) -> dict | None:
    """
    Filter and rank candidates for one outfit slot using gender, occasion,
    colour rules, and TF-IDF similarity as a style tie-breaker.
    """
    mask = _slot_mask(df, slot)
    candidates = df[mask].copy()
    candidates = candidates[candidates.index != item_index]

    if candidates.empty:
        return None

    # 1. Gender filtering: prefer exact gender, allow Unisex as fallback.
    preferred_genders, fallback_genders = _compatible_genders(source_row["gender"])
    allowed_genders = preferred_genders | fallback_genders
    gender_filtered = candidates[candidates["gender"].isin(allowed_genders)]
    if not gender_filtered.empty:
        candidates = gender_filtered

    # Compute rule-based scores vectorized where possible.
    gender_score = np.where(candidates["gender"].isin(preferred_genders), 3.0, 1.5)

    # 2. Occasion (usage) matching.
    src_usage = source_row["usage"]
    compat_usages = COMPATIBLE_USAGE.get(src_usage, set())
    if src_usage != "Unknown":
        usage_score = np.where(
            candidates["usage"] == src_usage,
            2.5,
            np.where(
                candidates["usage"].isin(compat_usages),
                1.5,
                np.where(candidates["usage"] == "Casual", 0.5, 0.0),
            ),
        )
    else:
        usage_score = np.zeros(len(candidates))

    # 3. Season bonus.
    src_season = source_row["season"]
    if src_season != "Unknown":
        season_score = np.where(candidates["season"] == src_season, 0.5, 0.0)
    else:
        season_score = np.zeros(len(candidates))

    # 4. Simple colour matching rule score.
    src_colour = source_row["baseColour"]
    colour_results = [
        _colour_score_and_note(src_colour, c) for c in candidates["baseColour"].tolist()
    ]
    colour_scores = np.array([res[0] for res in colour_results])

    # 5. TF-IDF similarity tie-breaker for stylistic coherence.
    candidate_indices = candidates.index.to_numpy()
    sim_scores = cosine_similarity(
        tfidf_matrix[item_index], tfidf_matrix[candidate_indices]
    ).flatten()

    total_scores = gender_score + usage_score + season_score + colour_scores + sim_scores
    best_pos = int(np.argmax(total_scores))
    best_idx = int(candidate_indices[best_pos])
    best_row = df.iloc[best_idx]
    _, colour_note = colour_results[best_pos]

    # Build a concise explanation for the UI.
    reason_parts = []
    if best_row["gender"] == source_row["gender"]:
        reason_parts.append(f"Matches {best_row['gender']}")
    else:
        reason_parts.append(f"{best_row['gender']} fit")

    if src_usage != "Unknown" and best_row["usage"] == src_usage:
        reason_parts.append(f"{src_usage} occasion")
    elif best_row["usage"] != "Unknown":
        reason_parts.append(f"{best_row['usage']} style")

    reason = f"{' + '.join(reason_parts)}; {colour_note}."

    return {
        "slot": SLOT_LABELS[slot],
        "index": best_idx,
        "item": best_row,
        "reason": reason,
    }


def build_outfit(df: pd.DataFrame, tfidf_matrix, item_index: int) -> dict:
    """
    Build a complete outfit around the selected product.
    - Regular clothing/footwear/accessories get the remaining slots from
      (topwear, bottomwear, footwear, accessory).
    - A dress (or saree / apparel set) replaces topwear and bottomwear,
      so only footwear and one accessory are recommended.
    """
    source_row = df.iloc[item_index]
    selected_slot = get_item_slot(source_row)

    if selected_slot == "dress":
        needed_slots = ["footwear", "accessory"]
        replaces_top_and_bottom = True
    else:
        all_slots = ["topwear", "bottomwear", "footwear", "accessory"]
        needed_slots = [s for s in all_slots if s != selected_slot]
        replaces_top_and_bottom = False

    recommendations = []
    for slot in needed_slots:
        pick = _pick_best_for_slot(df, tfidf_matrix, item_index, source_row, slot)
        if pick is not None:
            recommendations.append(pick)

    return {
        "selected_slot": selected_slot,
        "replaces_top_and_bottom": replaces_top_and_bottom,
        "recommendations": recommendations,
    }
