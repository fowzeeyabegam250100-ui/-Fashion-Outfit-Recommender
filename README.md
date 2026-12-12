# Fashion Outfit Recommender Using Content-Based Filtering

**Live App:** https://5w6hweofcw8jlgijddxnr4.streamlit.app/

A simple Python + Streamlit web application that recommends **similar fashion items** using **TF-IDF & Cosine Similarity**, and builds a **complete matching outfit** (topwear, bottomwear, footwear, and one accessory) using gender, occasion, and colour-matching rules.

---

## Project Structure

```text
fashion-outfit-recommender/
├── app.py              # Streamlit web interface (filters, images, recommendations, Precision@5)
├── recommender.py      # Data cleaning, TF-IDF vectorization, cosine similarity, Precision@5
├── outfit.py           # Rule-based outfit builder (gender, occasion, colour harmony, dress handling)
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── data/
    ├── styles.csv      # Product metadata from Kaggle
    └── images/         # Product images (<id>.jpg)
```

---

## Setup Steps

1. **Navigate to the project folder:**
   ```powershell
   cd C:\Users\DELL\.gemini\antigravity\scratch\fashion-outfit-recommender
   ```

2. **Dataset (`data/styles.csv` and `data/images/`):**
   - The Kaggle **Fashion Product Images (Small)** dataset (`paramaggarwal/fashion-product-images-small`) is included in this repository.
   - Kaggle lists the dataset license as MIT. See the [original dataset page](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small).

3. **Create and activate a virtual environment (if not already created):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

5. **Run the Streamlit app on localhost:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Then open `http://localhost:8501` in your browser.

---

## How TF-IDF and Cosine Similarity Work

### 1. Text Feature Construction
For every valid product (skipping malformed CSV rows and items without an image file), we combine six metadata columns into one text string:
- `productDisplayName`
- `gender`
- `articleType`
- `baseColour`
- `season`
- `usage`

### 2. TF-IDF (Term Frequency – Inverse Document Frequency)
`TfidfVectorizer(stop_words="english")` converts each item's text into a numerical vector:
- **TF (Term Frequency):** How often a word appears in a product's description.
- **IDF (Inverse Document Frequency):** Down-weights common words (like `"Men"` or `"Casual"`) that appear across thousands of products and gives higher weight to specific words (like `"Loafers"`, `"Maroon"`, or `"Kurta"`).

### 3. Cosine Similarity
Cosine similarity measures the cosine of the angle between two TF-IDF vectors:

$$\text{similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$

- Score ranges from **0** (no overlapping keywords) to **1** (identical keyword profile).
- Because we compute similarity for one selected item against all ~44,000 items at query time, it uses minimal memory and returns the top 5 recommendations in milliseconds.

---

## Evaluation Metric (Precision@5)

- We compute **Precision@5** by checking how many of the top 5 recommended items share the exact same `articleType` as the selected item.
- **Important Caveat:** Because `articleType` is included inside the TF-IDF input text, Precision@5 is only a rough sanity check—not an unbiased accuracy score—since the model is directly rewarded for matching a feature it already received as input.

---

## Limitations

- **No visual understanding:** Recommendations rely solely on text metadata (`styles.csv`), not on patterns, textures, or silhouettes inside the product images.
- **Rule-based outfit matching:** Outfit compatibility uses hand-crafted colour and occasion rules rather than learned real-world fashion pairings.
- **Metadata quality:** Some items in the dataset have missing/noisy `season` or `usage` tags, or generic product titles.
- **Cold-start for unseen vocabulary:** Rare typos or brand-specific terms do not match items described with different synonyms.

---

## Future Scope

- **Visual embeddings:** Combine TF-IDF metadata vectors with image embeddings (e.g., ResNet or CLIP) to match visual style, fabric texture, and pattern.
- **User feedback & personalization:** Add like/dislike buttons or session history to adapt recommendations to user preferences.
- **Price & weather filtering:** Incorporate budget ranges and real-time weather/season context.
- **Learned outfit compatibility:** Train a lightweight classifier or graph model on curated outfit sets instead of static colour rules.
