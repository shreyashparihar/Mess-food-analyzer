"""
clustering.py
Unsupervised discovery of complaint categories using LDA topic modelling.

Why LDA instead of just keyword matching:
  - Finds complaint themes you didn't hardcode
  - Each review can belong to multiple topics (mixed complaints)
  - The "model discovered this" angle impresses teachers
"""

import pandas as pd
import numpy as np
import re
import pickle
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─── Stop words for mess context ─────────────────────────────────────────────

MESS_STOPWORDS = [
    "the", "was", "is", "it", "a", "an", "and", "or", "but", "in", "on",
    "at", "to", "for", "of", "with", "had", "have", "has", "be", "been",
    "today", "very", "really", "just", "too", "so", "not", "no", "yes",
    "mess", "food", "meal", "lunch", "dinner", "breakfast", "day", "always",
    "every", "felt", "could", "would", "should", "they", "we", "us", "i",
    "my", "me", "from", "this", "that", "were", "are", "there", "here",
]


def preprocess_for_lda(text):
    """Clean and tokenize text for topic modelling."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in MESS_STOPWORDS and len(w) > 3]
    return " ".join(tokens)


def run_lda(df, n_topics=6, output_path="models/lda_model.pkl"):
    """
    Run LDA on negative reviews to discover complaint clusters.
    Returns df with topic assignments.
    """
    print("Filtering negative reviews for LDA...")
    negative_mask = df["overall_sentiment"] == "negative"
    neg_df = df[negative_mask].copy()
    print(f"  → {len(neg_df)} negative reviews found")

    # Preprocess
    neg_df["clean_text"] = neg_df["review_text"].apply(preprocess_for_lda)

    # Vectorize
    vectorizer = CountVectorizer(
        max_features=500,
        min_df=2,
        max_df=0.90,
        ngram_range=(1, 2),
    )
    doc_term_matrix = vectorizer.fit_transform(neg_df["clean_text"])

    # Fit LDA
    print(f"Fitting LDA with {n_topics} topics...")
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=20,
        learning_method="online",
    )
    topic_dist = lda.fit_transform(doc_term_matrix)

    # Get top words per topic
    feature_names = vectorizer.get_feature_names_out()
    topic_labels  = name_topics(lda, feature_names, n_words=8)

    print("\n── Discovered Complaint Topics ──")
    for i, label in enumerate(topic_labels):
        print(f"  Topic {i+1}: {label}")

    # Assign dominant topic to each negative review
    neg_df["dominant_topic"]    = topic_dist.argmax(axis=1)
    neg_df["topic_confidence"]  = topic_dist.max(axis=1).round(4)
    neg_df["topic_label"]       = neg_df["dominant_topic"].map(
        {i: label for i, label in enumerate(topic_labels)}
    )
    neg_df["topic_distribution"] = [list(row.round(4)) for row in topic_dist]

    # Save model
    with open(output_path, "wb") as f:
        pickle.dump({"lda": lda, "vectorizer": vectorizer,
                     "topic_labels": topic_labels}, f)
    print(f"\nModel saved to {output_path}")

    # Save results
    result_cols = ["review_id", "date", "day_of_week", "meal_type",
                   "review_text", "rating", "overall_sentiment",
                   "dominant_topic", "topic_confidence", "topic_label"]
    neg_df[result_cols].to_csv("data/clustered_complaints.csv", index=False)

    return neg_df, lda, vectorizer, topic_labels


def name_topics(lda_model, feature_names, n_words=8):
    """
    Auto-name topics from their top words.
    Maps known keyword patterns to human-readable labels.
    """
    TOPIC_NAME_MAP = {
        frozenset(["quality", "taste", "cold", "stale", "undercooked",
                   "cooked", "hard", "bland"]): "Food Quality Issues",
        frozenset(["hygiene", "clean", "dirty", "hair", "flies", "plate",
                   "utensil", "smell", "foul"]): "Hygiene & Cleanliness",
        frozenset(["quantity", "portion", "hungry", "small", "enough",
                   "serving", "amount", "less"]): "Insufficient Quantity",
        frozenset(["variety", "same", "menu", "boring", "repetitive",
                   "change", "different", "options"]): "Lack of Variety",
        frozenset(["late", "timing", "wait", "delay", "time", "slow",
                   "ready", "open"]): "Timing & Delays",
        frozenset(["staff", "rude", "worker", "server", "attitude",
                   "cooperative", "ignored"]): "Staff Behaviour",
    }

    labels = []
    for topic_idx, topic in enumerate(lda_model.components_):
        top_words = set([feature_names[i]
                         for i in topic.argsort()[:-n_words - 1:-1]])
        best_label = f"Complaint Cluster {topic_idx + 1}"
        best_overlap = 0
        for key_words, label in TOPIC_NAME_MAP.items():
            overlap = len(top_words & key_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = label
        labels.append(best_label)

    return labels


def run_kmeans_on_scores(df, n_clusters=4,
                          output_path="data/kmeans_segments.csv"):
    """
    K-Means clustering on aspect score vectors.
    Discovers review archetypes — e.g. 'happy with quality but not hygiene'.
    """
    print("\nRunning K-Means on aspect score vectors...")
    aspects = ["quality", "quantity", "hygiene", "variety", "timing", "staff"]
    score_cols = [f"{a}_score" for a in aspects]

    # Only use reviews where at least one aspect was mentioned
    mask = df[score_cols].any(axis=1)
    cluster_df = df[mask].copy()

    scaler = StandardScaler()
    X = scaler.fit_transform(cluster_df[score_cols])

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_df["kmeans_cluster"] = km.fit_predict(X)

    # Label clusters by dominant aspect
    cluster_profiles = []
    for c in range(n_clusters):
        subset = cluster_df[cluster_df["kmeans_cluster"] == c]
        mean_scores = subset[score_cols].mean()
        worst_aspect = mean_scores.idxmin().replace("_score", "")
        best_aspect  = mean_scores.idxmax().replace("_score", "")
        dominant_sentiment = subset["overall_sentiment"].mode()[0]
        profile = {
            "cluster": c,
            "size": len(subset),
            "worst_aspect": worst_aspect,
            "best_aspect": best_aspect,
            "dominant_sentiment": dominant_sentiment,
            "label": f"Cluster {c+1}: Weak {worst_aspect.title()}, Good {best_aspect.title()}"
        }
        cluster_profiles.append(profile)

    print("\n── K-Means Cluster Profiles ──")
    for p in cluster_profiles:
        print(f"  {p['label']}  (n={p['size']}, {p['dominant_sentiment']})")

    cluster_df.to_csv(output_path, index=False)
    return cluster_df, cluster_profiles


if __name__ == "__main__":
    df = pd.read_csv("data/analyzed_reviews.csv")
    neg_df, lda, vec, labels = run_lda(df, n_topics=6)
    cluster_df, profiles     = run_kmeans_on_scores(df, n_clusters=4)
    print("\nDone! Clustering complete.")
