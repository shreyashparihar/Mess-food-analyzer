"""
priority_ranker.py
The innovation layer of the project.

1. Scores each issue by: frequency × severity × recurrence weight
2. Detects RECURRING patterns (same complaint, same day/meal, multiple weeks)
3. Outputs a ranked action list the mess manager can actually use
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import json


ASPECTS = ["quality", "quantity", "hygiene", "variety", "timing", "staff"]

# Severity weights — hygiene complaints are more severe than variety
SEVERITY_WEIGHTS = {
    "hygiene":  1.0,
    "quality":  0.90,
    "quantity": 0.75,
    "timing":   0.65,
    "staff":    0.60,
    "variety":  0.50,
}


def compute_aspect_complaint_rates(df):
    """
    For each aspect, compute:
    - total complaints
    - complaint rate (% of reviews mentioning it negatively)
    - average severity (based on rating)
    - trend: is it getting worse over time?
    """
    df["date"] = pd.to_datetime(df["date"])
    n_total = len(df)
    results = []

    for aspect in ASPECTS:
        col = f"{aspect}_sentiment"
        if col not in df.columns:
            continue

        neg_mask   = df[col] == "negative"
        n_negative = neg_mask.sum()

        if n_negative == 0:
            continue

        complaint_rate = round(n_negative / n_total * 100, 2)

        # Average rating of reviews with this complaint
        avg_rating = df.loc[neg_mask, "rating"].mean()
        severity   = round((5 - avg_rating) / 4, 4)  # normalize 0–1

        # Trend: compare first half vs second half complaint rate
        mid_date   = df["date"].median()
        early_neg  = (df[df["date"] <= mid_date][col] == "negative").mean()
        late_neg   = (df[df["date"] >  mid_date][col] == "negative").mean()
        trend_delta = round(late_neg - early_neg, 4)
        trend = "worsening" if trend_delta > 0.03 else \
                "improving"  if trend_delta < -0.03 else "stable"

        # Priority score
        priority = round(
            complaint_rate * SEVERITY_WEIGHTS[aspect] * (1 + max(0, trend_delta)),
            3
        )

        results.append({
            "aspect":          aspect.title(),
            "total_complaints": int(n_negative),
            "complaint_rate_%": complaint_rate,
            "avg_severity":     round(severity, 3),
            "trend":            trend,
            "trend_delta":      trend_delta,
            "priority_score":   priority,
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values("priority_score", ascending=False).reset_index(drop=True)
    result_df["rank"] = result_df.index + 1
    return result_df


def detect_recurring_patterns(df, min_occurrences=3):
    """
    Detect patterns like:
    'Hygiene complaints on Monday Dinner have occurred in 4+ different weeks'

    A pattern is 'recurring' if the same (aspect, day, meal) combo appears
    across at least min_occurrences different calendar weeks.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week"] = df["date"].dt.isocalendar().week

    patterns = []

    for aspect in ASPECTS:
        col = f"{aspect}_sentiment"
        if col not in df.columns:
            continue

        neg_df = df[df[col] == "negative"]

        for day in df["day_of_week"].unique():
            for meal in df["meal_type"].unique():
                subset = neg_df[
                    (neg_df["day_of_week"] == day) &
                    (neg_df["meal_type"]   == meal)
                ]
                if len(subset) == 0:
                    continue

                weeks_appeared = subset["week"].nunique()
                total_slots    = df[
                    (df["day_of_week"] == day) &
                    (df["meal_type"]   == meal)
                ]["week"].nunique()

                recurrence_rate = weeks_appeared / max(total_slots, 1)

                if weeks_appeared >= min_occurrences:
                    patterns.append({
                        "aspect":          aspect.title(),
                        "day":             day,
                        "meal":            meal,
                        "weeks_appeared":  int(weeks_appeared),
                        "total_weeks":     int(total_slots),
                        "recurrence_rate": round(recurrence_rate, 3),
                        "is_structural":   recurrence_rate > 0.50,
                        "alert_message":   (
                            f"🚨 {aspect.title()} complaints on {day} {meal} "
                            f"have appeared in {weeks_appeared} separate weeks "
                            f"({recurrence_rate*100:.0f}% recurrence). "
                            f"{'STRUCTURAL ISSUE — needs immediate fix.' if recurrence_rate > 0.50 else 'Monitor closely.'}"
                        )
                    })

    pattern_df = pd.DataFrame(patterns)
    if len(pattern_df) > 0:
        pattern_df = pattern_df.sort_values(
            ["is_structural", "recurrence_rate"], ascending=False
        ).reset_index(drop=True)

    return pattern_df


def compute_heatmap_data(df):
    """
    Compute complaint intensity per (day, meal) combination.
    Used for the heatmap in the dashboard.
    """
    days  = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday"]
    meals = ["Breakfast", "Lunch", "Dinner"]

    heatmap = {}
    for aspect in ASPECTS:
        col = f"{aspect}_sentiment"
        if col not in df.columns:
            continue
        matrix = []
        for meal in meals:
            row = []
            for day in days:
                subset = df[
                    (df["day_of_week"] == day) &
                    (df["meal_type"]   == meal)
                ]
                if len(subset) == 0:
                    row.append(0)
                else:
                    neg_rate = (subset[col] == "negative").mean()
                    row.append(round(neg_rate, 3))
            matrix.append(row)
        heatmap[aspect] = {
            "days":   days,
            "meals":  meals,
            "matrix": matrix,
        }
    return heatmap


def generate_action_recommendations(priority_df, pattern_df):
    """
    Generate plain-English action recommendations for mess management.
    """
    recommendations = []

    for _, row in priority_df.iterrows():
        aspect = row["aspect"]
        rate   = row["complaint_rate_%"]
        trend  = row["trend"]

        if rate < 10:
            continue  # Not significant enough

        action = {
            "rank":     int(row["rank"]),
            "aspect":   aspect,
            "urgency":  "HIGH" if row["priority_score"] > 20 else
                        "MEDIUM" if row["priority_score"] > 10 else "LOW",
            "finding":  f"{rate:.1f}% of reviews mention {aspect.lower()} issues.",
            "trend_note": f"Complaints are {trend}.",
            "recommendation": _get_recommendation(aspect.lower(), trend),
        }
        recommendations.append(action)

    # Add pattern-based alerts
    if len(pattern_df) > 0:
        structural = pattern_df[pattern_df["is_structural"] == True]
        for _, row in structural.iterrows():
            recommendations.append({
                "rank":     "PATTERN",
                "aspect":   row["aspect"],
                "urgency":  "CRITICAL",
                "finding":  row["alert_message"],
                "trend_note": f"Recurrence rate: {row['recurrence_rate']*100:.0f}%",
                "recommendation": f"Investigate root cause of {row['aspect'].lower()} "
                                  f"issues specifically on {row['day']} {row['meal']}.",
            })

    return recommendations


def _get_recommendation(aspect, trend):
    recs = {
        "hygiene":  "Conduct immediate deep cleaning. Audit food storage temperatures. "
                    "Check vendor supply chain hygiene standards.",
        "quality":  "Review cooking procedures with kitchen staff. "
                    "Increase quality checks before serving. Source better ingredients.",
        "quantity": "Increase per-serving portions by 15-20%. "
                    "Ensure sufficient stock before each meal.",
        "variety":  "Redesign weekly menu with non-repeating items. "
                    "Introduce at least one new dish per week.",
        "timing":   "Set strict preparation start times 45 mins before serving. "
                    "Assign dedicated prep staff per meal.",
        "staff":    "Conduct customer service training. "
                    "Introduce weekly staff feedback sessions.",
    }
    base = recs.get(aspect, "Review and address this area.")
    if trend == "worsening":
        base = "⚠️ WORSENING TREND. Urgent action needed. " + base
    return base


def run_full_analysis(input_path="data/analyzed_reviews.csv"):
    """Run complete priority analysis and save outputs."""
    print("Loading analyzed reviews...")
    df = pd.read_csv(input_path)

    print("\n── Priority Ranking ──")
    priority_df = compute_aspect_complaint_rates(df)
    print(priority_df[["rank", "aspect", "complaint_rate_%",
                        "trend", "priority_score"]].to_string(index=False))
    priority_df.to_csv("data/priority_rankings.csv", index=False)

    print("\n── Recurring Patterns ──")
    pattern_df = detect_recurring_patterns(df, min_occurrences=3)
    if len(pattern_df) > 0:
        print(pattern_df[["aspect", "day", "meal",
                           "weeks_appeared", "recurrence_rate",
                           "is_structural"]].to_string(index=False))
        pattern_df.to_csv("data/recurring_patterns.csv", index=False)
    else:
        print("  No significant recurring patterns found.")
        pd.DataFrame().to_csv("data/recurring_patterns.csv", index=False)

    print("\n── Action Recommendations ──")
    recommendations = generate_action_recommendations(priority_df, pattern_df)
    for r in recommendations:
        print(f"\n  [{r['urgency']}] #{r['rank']} — {r['aspect']}")
        print(f"  Finding: {r['finding']}")
        print(f"  Action:  {r['recommendation'][:80]}...")

    with open("data/recommendations.json", "w") as f:
        json.dump(recommendations, f, indent=2)

    heatmap = compute_heatmap_data(df)
    with open("data/heatmap_data.json", "w") as f:
        json.dump(heatmap, f, indent=2)

    print("\n✅ All outputs saved to data/")
    return priority_df, pattern_df, recommendations


if __name__ == "__main__":
    run_full_analysis()
