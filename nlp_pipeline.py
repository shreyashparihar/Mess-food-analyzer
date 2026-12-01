"""
nlp_pipeline.py
Aspect-Based Sentiment Analysis pipeline.

For each review:
  1. Detects which aspects are mentioned (quality, quantity, hygiene, variety, timing, staff)
  2. Assigns sentiment per aspect using VADER
  3. Returns enriched dataframe
"""

import pandas as pd
import numpy as np
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ─── Aspect keyword map ──────────────────────────────────────────────────────

ASPECT_KEYWORDS = {
    "quality": [
        "taste", "tasty", "tasteless", "quality", "delicious", "bland", "stale",
        "fresh", "cooked", "undercooked", "overcooked", "cold", "hot", "warm",
        "smell", "smelled", "raw", "soggy", "hard", "soft", "edible", "inedible",
        "disappointing", "excellent", "good", "bad", "terrible", "chapati",
        "dal", "rice", "sabzi", "curry", "roti",
    ],
    "quantity": [
        "quantity", "portion", "serving", "amount", "enough", "insufficient",
        "hungry", "full", "more", "less", "small", "large", "generous",
        "refill", "extra", "size", "reduced",
    ],
    "hygiene": [
        "hygiene", "hygienic", "clean", "dirty", "unhygienic", "hair", "insect",
        "fly", "flies", "stain", "smell", "foul", "contaminated", "utensil",
        "plate", "spoon", "washed", "sanitation", "pest", "cockroach",
        "disgusting", "gross", "unhealthy", "stored",
    ],
    "variety": [
        "variety", "menu", "options", "same", "repetitive", "boring", "change",
        "different", "new", "special", "choice", "diverse", "monotonous",
        "rotation", "items", "dishes",
    ],
    "timing": [
        "timing", "time", "late", "early", "delay", "wait", "schedule",
        "ready", "open", "closed", "slow", "fast", "minutes", "hours", "punctual",
    ],
    "staff": [
        "staff", "worker", "server", "rude", "polite", "helpful", "friendly",
        "attitude", "behaviour", "behavior", "cooperative", "ignored", "service",
        "person", "people", "uncle", "aunty",
    ],
}

analyzer = SentimentIntensityAnalyzer()


def clean_text(text):
    """Basic text cleaning."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z\s.,!?']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def detect_aspects(text):
    """Return list of aspects mentioned in a review."""
    text_lower = text.lower()
    found = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            found.append(aspect)
    # If nothing detected, mark as general
    if not found:
        found = ["quality"]
    return found


def get_aspect_sentiment(text, aspect):
    """
    Get sentiment score for a specific aspect.
    Finds sentences containing aspect keywords and scores them.
    Returns: 'positive', 'negative', or 'neutral' + compound score
    """
    sentences = re.split(r"[.,!?]", text)
    keywords  = ASPECT_KEYWORDS[aspect]

    relevant_sentences = [
        s for s in sentences
        if any(kw in s.lower() for kw in keywords)
    ]

    if not relevant_sentences:
        # Fall back to full review sentiment
        relevant_sentences = [text]

    scores = [analyzer.polarity_scores(s)["compound"] for s in relevant_sentences]
    avg_score = np.mean(scores)

    if avg_score >= 0.05:
        label = "positive"
    elif avg_score <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return label, round(avg_score, 4)


def analyze_review(row):
    """Full aspect-level analysis for one review."""
    text    = clean_text(str(row["review_text"]))
    aspects = detect_aspects(text)

    result = {
        "review_id":         row["review_id"],
        "date":              row["date"],
        "day_of_week":       row["day_of_week"],    
        "meal_type":         row["meal_type"],
        "hostel":            row["hostel"],
        "review_text":       row["review_text"],
        "rating":            row["rating"],
        "detected_aspects":  aspects,
        "n_aspects":         len(aspects),
    }

    # Overall sentiment from full review
    overall = analyzer.polarity_scores(text)  #polarity scores -> from vader sentiment it analyzes texts and returns sentiment scores
    result["overall_compound"] = round(overall["compound"], 4) #picking only
    if overall["compound"] >= 0.05:
        result["overall_sentiment"] = "positive"
    elif overall["compound"] <= -0.05:
        result["overall_sentiment"] = "negative"
    else:
        result["overall_sentiment"] = "neutral"

    # Per-aspect sentiment scores
    all_aspects = list(ASPECT_KEYWORDS.keys())
    for aspect in all_aspects:
        if aspect in aspects:
            label, score = get_aspect_sentiment(text, aspect)
        else:
            label, score = "not_mentioned", 0.0
        result[f"{aspect}_sentiment"] = label
        result[f"{aspect}_score"]     = score

    return result


def run_pipeline(input_path="data/mess_reviews.csv",
                 output_path="data/analyzed_reviews.csv"):
    """Run full NLP pipeline on all reviews."""
    print("Loading reviews...")
    df = pd.read_csv(input_path)

    print(f"Analyzing {len(df)} reviews...")
    results = [analyze_review(row) for _, row in df.iterrows()]
    analyzed_df = pd.DataFrame(results)

    # Explode aspects for easy filtering
    analyzed_df.to_csv(output_path, index=False)
    print(f"Saved analyzed reviews to {output_path}")

    # Quick summary
    print("\n── Sentiment Distribution ──")
    print(analyzed_df["overall_sentiment"].value_counts())

    print("\n── Aspect Detection Frequency ──")
    aspects = list(ASPECT_KEYWORDS.keys())
    for asp in aspects:
        mentioned = (analyzed_df[f"{asp}_sentiment"] != "not_mentioned").sum()
        print(f"  {asp:<12}: {mentioned} reviews ({mentioned/len(df)*100:.1f}%)")

    return analyzed_df


if __name__ == "__main__":
    df = run_pipeline()
    print("\nSample output:")
    print(df[["review_id", "day_of_week", "meal_type",
              "overall_sentiment", "hygiene_sentiment",
              "quality_sentiment"]].head(10))
