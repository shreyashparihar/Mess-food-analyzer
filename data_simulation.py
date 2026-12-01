"""
data_simulation.py
Generates realistic mess feedback data with intentional patterns baked in.
Patterns:
  - Monday dinner → hygiene complaints spike
  - Sunday lunch  → mostly positive (special menu)
  - Weekday breakfast → quantity complaints common
  - Friday dinner  → variety complaints spike
"""



import pandas as pd
import random
import numpy as np
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)     #controls randomness

# ─── Review templates per aspect ────────────────────────────────────────────

TEMPLATES = {
    "quality": {
        "negative": [
            "The food was completely cold and tasteless today.",
            "Dal was undercooked, rice was stale.",
            "Sabzi had no taste at all, very disappointing.",
            "Food quality has gone down drastically this week.",
            "The curry smelled off, couldn't eat it.",
            "Chapati was hard as a rock, not edible.",
        ],
        "positive": [
            "Food quality was really good today!",
            "Dal makhani was excellent, well cooked.",
            "Chapati was soft and fresh, loved it.",
            "Today's meal was tasty and well prepared.",
        ],
        "neutral": [
            "Food was okay, nothing special.",
            "Average quality, could be better.",
        ],
    },
    "quantity": {
        "negative": [
            "Portions are too small, always leave hungry.",
            "They gave very little sabzi, not enough for one person.",
            "Rice quantity was insufficient today.",
            "Had to ask three times for more dal.",
            "Serving size has reduced a lot recently.",
        ],
        "positive": [
            "Good quantity today, felt full.",
            "Generous portions, appreciated it.",
        ],
        "neutral": [
            "Quantity was average.",
            "Serving size was okay I guess.",
        ],
    },
    "hygiene": {
        "negative": [
            "Found a hair in my food, absolutely disgusting.",
            "Plates were not clean, had leftover food stains.",
            "The serving area looked very dirty today.",
            "Flies hovering around the food counter.",
            "Food tasted like it was reheated and not stored properly.",
            "Kitchen area seems unclean, very unhygienic.",
            "Utensils had a foul smell, not washed properly.",
            "Insects found inside the food",
        ],
        "positive": [
            "Mess was very clean today, good job!",
            "Hygienic serving, all utensils were clean.",
        ],
        "neutral": [
            "Cleanliness was acceptable.",
            "satisfied with mess cleanliness"
        ],
    },
    "variety": {
        "negative": [
            "Same menu every single day, so boring.",
            "No variety at all, dal chawal every day.",
            "Why can't they change the menu once in a while?",
            "Repetitive food, need more options.",
            "Same sabzi for the third day in a row.",
        ],
        "positive": [
            "Good variety today, different items than usual.",
            "Appreciated the new dish on the menu!",
            "Special menu was great, please do this more often.",
        ],
        "neutral": [
            "Menu was standard, nothing new.",
        ],
    },
    "timing": {
        "negative": [
            "Mess opened 20 minutes late today.",
            "Food was not ready at the scheduled time.",
            "Had to wait too long, missed my class.",
            "Dinner was served very late today.",
            "Waiting queue was too long",
            "Food came too sloww"
        ],
        "positive": [
            "Food was ready on time today, good.",
            "Timings were perfect today.",
        ],
        "neutral": [
            "Timing was okay.",
        ],
    },
    "staff": {
        "negative": [
            "Staff was very rude when I asked for extra serving.",
            "Workers were not cooperative at all.",
            "The serving staff ignored students waiting in line.",
            "The staff was agressive and was cussing",
        ],
        "positive": [
            "Staff was polite and helpful today.",
            "Workers were friendly, made the experience better.",
            "Good attitude from the mess workers.",
        ],
        "neutral": [
            "Staff behavior was normal.",
        ],
    },
}

MEAL_TYPES   = ["Breakfast", "Lunch", "Dinner"]
DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

HOSTELS = ["H1", "H2", "H3", "H4"]


def sentiment_weights(day, meal):
    """
    Returns (neg_prob, neu_prob, pos_prob) per aspect given day+meal.
    Intentional patterns baked in here.
    """
    weights = {
        "quality":  [0.35, 0.30, 0.35],
        "quantity": [0.40, 0.30, 0.30],
        "hygiene":  [0.25, 0.40, 0.35],
        "variety":  [0.40, 0.30, 0.30],
        "timing":   [0.30, 0.40, 0.30],
        "staff":    [0.20, 0.50, 0.30],
    }

    # Monday dinner → hygiene spike
    if day == "Monday" and meal == "Dinner":
        weights["hygiene"] = [0.70, 0.20, 0.10]
        weights["quality"] = [0.55, 0.25, 0.20]

    # Sunday lunch → mostly positive (special menu)
    if day == "Sunday" and meal == "Lunch":
        weights["quality"]  = [0.10, 0.20, 0.70]
        weights["variety"]  = [0.10, 0.20, 0.70]
        weights["quantity"] = [0.10, 0.20, 0.70]

    # Weekday breakfast → quantity complaints
    if day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"] and meal == "Breakfast":
        weights["quantity"] = [0.60, 0.25, 0.15]

    # Friday dinner → variety complaints
    if day == "Friday" and meal == "Dinner":
        weights["variety"] = [0.65, 0.25, 0.10]

    return weights


def pick_sentiment(weights_list):
    return random.choices(["negative", "neutral", "positive"], weights=weights_list)[0]


def generate_review(day, meal, date):
    weights   = sentiment_weights(day, meal)
    aspects   = random.sample(list(TEMPLATES.keys()), k=random.randint(1, 3))
    sentences = []
    overall_sentiments = []

    for aspect in aspects:
        sentiment = pick_sentiment(weights[aspect])
        sentence  = random.choice(TEMPLATES[aspect][sentiment])
        sentences.append(sentence)
        overall_sentiments.append(sentiment)

    # Derive overall rating
    neg_count = overall_sentiments.count("negative")
    pos_count = overall_sentiments.count("positive")
    if neg_count > pos_count:
        rating = random.randint(1, 3)
    elif pos_count > neg_count:
        rating = random.randint(3, 5)
    else:
        rating = 3

    review_text = " ".join(sentences)

    return {
        "date":             date.strftime("%Y-%m-%d"),
        "day_of_week":      day,
        "meal_type":        meal,
        "hostel":           random.choice(HOSTELS),
        "review_text":      review_text,
        "rating":           rating,
        "primary_aspects":  ", ".join(aspects),
    }


def generate_dataset(n_reviews=900, start_date="2024-01-01"):
    start = datetime.strptime(start_date, "%Y-%m-%d")
    records = []

    for i in range(n_reviews):
        date  = start + timedelta(days=random.randint(0, 89))  # 3 months
        day   = DAYS_OF_WEEK[date.weekday() % 7]
        meal  = random.choices(MEAL_TYPES, weights=[0.25, 0.40, 0.35])[0]
        record = generate_review(day, meal, date)
        records.append(record)

    df = pd.DataFrame(records)
    df = df.sort_values("date").reset_index(drop=True)
    df["review_id"] = df.index + 1
    return df


if __name__ == "__main__":
    df = generate_dataset(900)
    df.to_csv("data/mess_reviews.csv", index=False)
    print(f"Generated {len(df)} reviews")
    print(df.head())
    print("\nRating distribution:")
    print(df["rating"].value_counts().sort_index())
    print("\nDay distribution:")
    print(df["day_of_week"].value_counts())
