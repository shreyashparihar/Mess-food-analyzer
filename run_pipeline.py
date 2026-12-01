"""
run_pipeline.py
Master script — run this once to generate all data and models.
Order: simulate → analyze → cluster → rank → ready for dashboard

Usage:
    python run_pipeline.py
"""

import os
import sys


def step(msg):
    print(f"\n{'='*55}")
    print(f"  {msg}")
    print(f"{'='*55}")


if __name__ == "__main__":

    # ── Step 1: Generate simulated data ──────────────────────
    step("STEP 1/4 — Checking review data")
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    if not os.path.exists("data/mess_reviews.csv"):
        from data_simulation import generate_dataset
        df = generate_dataset(900)
        df.to_csv("data/mess_reviews.csv", index=False)
        print(f"✅ Generated {len(df)} reviews → data/mess_reviews.csv")
    else:
        import pandas as pd
        df = pd.read_csv("data/mess_reviews.csv")
        print(f"✅ Found existing data — {len(df)} reviews (including manual submissions)")

    # ── Step 2: NLP pipeline ──────────────────────────────────
    step("STEP 2/4 — Running NLP aspect sentiment pipeline")
    from nlp_pipeline import run_pipeline
    analyzed_df = run_pipeline(
        input_path="data/mess_reviews.csv",
        output_path="data/analyzed_reviews.csv"
    )
    print("✅ Aspect-level sentiment analysis complete")

    # ── Step 3: Clustering ────────────────────────────────────
    step("STEP 3/4 — Running LDA clustering on complaints")
    from clustering import run_lda, run_kmeans_on_scores
    import pandas as pd
    df2 = pd.read_csv("data/analyzed_reviews.csv")
    run_lda(df2, n_topics=6, output_path="models/lda_model.pkl")
    run_kmeans_on_scores(df2, n_clusters=4)
    print("✅ Clustering complete")

    # ── Step 4: Priority ranking ──────────────────────────────
    step("STEP 4/4 — Computing priority rankings and patterns")
    from priority_ranker import run_full_analysis
    run_full_analysis("data/analyzed_reviews.csv")
    print("✅ Priority rankings and patterns saved")

    # ── Done ──────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  ALL STEPS COMPLETE!")
    print("  Now run:  streamlit run app.py")
    print(f"{'='*55}\n")
