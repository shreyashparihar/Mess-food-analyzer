# 🍽️ Mess Food Feedback Analyzer
### BTP Project — ML + NLP System for Mess Management

---

## What This Project Does

A 3-layer intelligent feedback analysis system:

| Layer | What it does | ML used |
|-------|-------------|---------|
| 1 — Sentiment | Classifies each review as positive/neutral/negative | VADER (rule-based NLP) |
| 2 — Aspect Analysis | Breaks reviews into 6 aspects & scores each separately | Keyword + NLP pipeline |
| 3 — Pattern Detection | Finds recurring structural issues across days/meals | LDA + K-Means + Statistics |

**Output:** A Streamlit dashboard with heatmaps, priority action rankings, and recurring pattern alerts.

---

## Project Structure

```
mess_feedback/
├── data_simulation.py    ← generates 900 realistic reviews with patterns baked in
├── nlp_pipeline.py       ← aspect-based sentiment analysis (6 aspects per review)
├── clustering.py         ← LDA topic modelling + K-Means on complaint vectors
├── priority_ranker.py    ← scores issues by frequency × severity × recurrence
├── run_pipeline.py       ← master script: runs all 4 steps in order
├── app.py                ← Streamlit dashboard (6 pages)
├── requirements.txt
├── data/                 ← generated CSV/JSON files (created after running pipeline)
└── models/               ← saved LDA model (created after running pipeline)
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (generates data + models)
python run_pipeline.py

# 3. Launch the dashboard
streamlit run app.py
```

---

## The 6 Aspects Tracked

1. **Quality** — taste, freshness, cooking
2. **Quantity** — portion size, serving amount
3. **Hygiene** — cleanliness, utensils, food safety
4. **Variety** — menu diversity, repetition
5. **Timing** — meal readiness, delays
6. **Staff** — behaviour, responsiveness

---

## Intentional Data Patterns (Teacher Explanation)

These patterns were engineered into the simulated data to demonstrate the system's ability to detect real structural issues:

| Pattern | What you'll see in the heatmap |
|---------|-------------------------------|
| Monday Dinner → Hygiene spike | High complaint rate on Mon Dinner hygiene heatmap |
| Sunday Lunch → Mostly positive | Low complaint rate across all aspects |
| Weekday Breakfast → Quantity issues | Elevated quantity complaints Mon–Fri mornings |
| Friday Dinner → Variety complaints | Variety heatmap shows Friday Dinner as dark red |

---

## Innovation Angle (for teacher Q&A)

**Existing systems:** Collect star ratings → show average → done.

**This system adds:**
1. **Aspect-level granularity** — not just "bad review" but "hygiene was bad, staff was fine"
2. **Temporal pattern detection** — "this isn't a one-off, it's happened 4 weeks in a row"
3. **Priority scoring** — hygiene complaint × 3 weeks running scores higher than variety complaint last Tuesday
4. **Actionable recommendations** — tells the mess manager what to fix AND in what order

---

## Teacher Q&A Answers

**Q: What is your project?**
A: An intelligent mess feedback analysis system that identifies specific aspects causing dissatisfaction, detects recurring structural problems across days and meals, and ranks them by priority so management knows what to fix first.

**Q: What did you do technically?**
A: Built a 3-stage pipeline: (1) VADER-based aspect sentiment analysis decomposing each review into 6 dimensions, (2) LDA topic modelling on negative reviews to discover complaint clusters unsupervised, (3) a priority scoring engine that weighs frequency × severity × recurrence to rank actionable interventions.

**Q: What's your innovation?**
A: Normal feedback systems say "people are unhappy." Mine says "hygiene complaints on Monday dinner have appeared in 7 out of 8 monitored weeks — this is structural, not random — and it should be fixed before variety issues because its severity weight is higher." That's the difference between data and actionable intelligence.

---

## Stack

- Python, pandas, numpy
- scikit-learn (K-Means, LDA)
- vaderSentiment (aspect-level NLP)
- Streamlit (dashboard)
- Plotly (interactive charts + heatmaps)
