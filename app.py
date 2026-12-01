"""
app.py
Streamlit dashboard for the Mess Food Feedback Analyzer.

Run with:  streamlit run app.py

Pages:
  1. Overview       — key metrics + overall sentiment
  2. Complaint Heatmap — by day × meal for each aspect
  3. Priority Actions — ranked fix list with urgency
  4. Pattern Alerts  — recurring structural issues
  5. Topic Explorer  — LDA cluster breakdown
  6. Review Browser  — search and filter raw reviews
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

# Set default plotly template
pio.templates.default = "plotly_white"

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Mess Feedback Analyzer",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Global Typography & Spacing */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #0F172A;
    }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
        max-width: 1280px;
    }

    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 0.5rem;
        padding: 1.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.06);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    div[data-testid="metric-container"] label {
        font-weight: 500 !important;
        color: #64748B !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        font-size: 1.875rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }

    /* General Card Container (for charts/tables) */
    .stCard {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 0.5rem;
        padding: 1.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.06);
        margin-bottom: 1.5rem;
    }

    /* Custom Alert Classes */
    .alert-critical {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 4px solid #EF4444;
        padding: 1rem 1.25rem;
        border-radius: 0.375rem;
        margin: 0.75rem 0;
        color: #7F1D1D;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
    }

    .alert-high {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #F59E0B;
        padding: 1rem 1.25rem;
        border-radius: 0.375rem;
        margin: 0.75rem 0;
        color: #78350F;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
    }

    .alert-medium {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 4px solid #3B82F6;
        padding: 1rem 1.25rem;
        border-radius: 0.375rem;
        margin: 0.75rem 0;
        color: #1E3A8A;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
    }

    /* Section Titles */
    .section-title {
        font-size: 1.125rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #E2E8F0;
    }

    /* Main Page Header */
    .page-header {
        font-size: 1.875rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
        margin-top: 0;
    }
    .page-subtitle {
        font-size: 0.875rem;
        color: #64748B;
        margin-bottom: 2rem;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    
    /* Sidebar Navigation Pills */
    [data-testid="stSidebar"] div[role="radiogroup"] > label {
        padding: 0.5rem 0.75rem;
        background-color: transparent;
        border-radius: 0.375rem;
        margin-bottom: 0.25rem;
        transition: all 0.15s ease;
        cursor: pointer;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: #F8FAFC;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
        display: none;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
        background-color: #EEF2FF;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] p {
        color: #4F46E5 !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data loading ─────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    analyzed    = pd.read_csv("data/analyzed_reviews.csv")
    priority    = pd.read_csv("data/priority_rankings.csv")
    analyzed["date"] = pd.to_datetime(analyzed["date"])

    patterns_path = "data/recurring_patterns.csv"
    patterns = pd.read_csv(patterns_path) if os.path.getsize(patterns_path) > 5 else pd.DataFrame()

    with open("data/recommendations.json") as f:
        recommendations = json.load(f)
    with open("data/heatmap_data.json") as f:
        heatmap_data = json.load(f)

    clusters_path = "data/clustered_complaints.csv"
    clusters = pd.read_csv(clusters_path) if os.path.exists(clusters_path) else pd.DataFrame()

    return analyzed, priority, patterns, recommendations, heatmap_data, clusters


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def sidebar(df):
    st.sidebar.image("https://img.icons8.com/fluency/96/food-bar.png", width=60)
    st.sidebar.title("Mess Feedback Analyzer")
    st.sidebar.markdown("---")

    page = st.sidebar.radio("Navigate", [
        "📊 Overview",
        "🗓️ Complaint Heatmap",
        "🎯 Priority Actions",
        "🚨 Pattern Alerts",
        "🔍 Topic Clusters",
        "📝 Review Browser",
        "✍️ Submit Review",
    ])

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Filters**")
    meals = st.sidebar.multiselect(
        "Meal type",
        options=["Breakfast", "Lunch", "Dinner"],
        default=["Breakfast", "Lunch", "Dinner"],
    )
    hostels = st.sidebar.multiselect(
        "Hostel",
        options=sorted(df["hostel"].unique()),
        default=sorted(df["hostel"].unique()),
    )
    date_range = st.sidebar.date_input(
        "Date range",
        value=[df["date"].min(), df["date"].max()],
    )

    return page, meals, hostels, date_range


def apply_filters(df, meals, hostels, date_range):
    mask = (
        df["meal_type"].isin(meals) &
        df["hostel"].isin(hostels) &
        (df["date"] >= pd.Timestamp(date_range[0])) &
        (df["date"] <= pd.Timestamp(date_range[1]))
    )
    return df[mask]


# ─── Pages ────────────────────────────────────────────────────────────────────

def page_overview(df, priority_df):
    st.markdown('<h1 class="page-header">Overview</h1>', unsafe_allow_html=True)
    st.markdown(f'<p class="page-subtitle">Analyzing {len(df):,} reviews from {df["date"].min().date()} to {df["date"].max().date()}</p>', unsafe_allow_html=True)

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Reviews",    f"{len(df):,}")
    col2.metric("Avg Rating",       f"{df['rating'].mean():.2f} / 5")
    neg_pct = (df["overall_sentiment"] == "negative").mean() * 100
    col3.metric("Negative Reviews", f"{neg_pct:.1f}%")
    top_issue = priority_df.iloc[0]["aspect"] if len(priority_df) > 0 else "N/A"
    col4.metric("Top Issue",        top_issue)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    # Sentiment distribution
    with col_a:
        st.markdown('<div class="section-title">Overall Sentiment Distribution</div>',
                    unsafe_allow_html=True)
        sent_counts = df["overall_sentiment"].value_counts()
        colors = {"positive": "#10B981", "neutral": "#94A3B8", "negative": "#EF4444"}
        fig = px.pie(
            values=sent_counts.values,
            names=sent_counts.index,
            color=sent_counts.index,
            color_discrete_map=colors,
            hole=0.4,
        )
        fig.update_layout(margin=dict(t=10, b=10), height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Rating over time
    with col_b:
        st.markdown('<div class="section-title">Average Rating Over Time</div>',
                    unsafe_allow_html=True)
        weekly = df.resample("W", on="date")["rating"].mean().reset_index()
        fig2 = px.line(weekly, x="date", y="rating",
                       markers=True,
                       color_discrete_sequence=["#4F46E5"])
        fig2.update_layout(yaxis_range=[1, 5], height=300,
                           margin=dict(t=10, b=10))
        fig2.add_hline(y=3, line_dash="dash", line_color="gray", opacity=0.5)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # Complaint rate per aspect
    st.markdown('<div class="section-title">Complaint Rate by Aspect</div>',
                unsafe_allow_html=True)
    aspect_colors = {
        "Hygiene": "#EF4444", "Quality": "#F59E0B", "Quantity": "#3B82F6",
        "Timing": "#8B5CF6", "Staff": "#64748B", "Variety": "#10B981",
    }
    fig3 = px.bar(
        priority_df,
        x="aspect", y="complaint_rate_%",
        color="aspect",
        color_discrete_map=aspect_colors,
        text="complaint_rate_%",
    )
    fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig3.update_layout(showlegend=False, height=350,
                       yaxis_title="Complaint Rate (%)",
                       xaxis_title="Aspect",
                       margin=dict(t=20, b=10))
    st.plotly_chart(fig3, use_container_width=True)


def page_heatmap(df, heatmap_data):
    st.markdown('<h1 class="page-header">Complaint Heatmap</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Spot recurring problem slots instantly (darker = higher complaint rate).</p>', unsafe_allow_html=True)

    aspects = list(heatmap_data.keys())
    selected_aspect = st.selectbox("Select aspect to visualise", options=aspects,
                                   format_func=lambda x: x.title())

    data = heatmap_data[selected_aspect]
    matrix = np.array(data["matrix"])

    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=data["days"],
        y=data["meals"],
        colorscale="RdYlGn_r",
        zmin=0, zmax=1,
        text=np.round(matrix * 100, 1),
        texttemplate="%{text}%",
        hoverongaps=False,
        colorbar=dict(title="Complaint Rate"),
    ))
    fig.update_layout(
        title=f"{selected_aspect.title()} Complaints — Day × Meal Heatmap",
        height=350,
        xaxis_title="Day of Week",
        yaxis_title="Meal",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Worst slots
    st.markdown("**Worst slots for this aspect:**")
    worst = []
    for mi, meal in enumerate(data["meals"]):
        for di, day in enumerate(data["days"]):
            val = matrix[mi][di]
            if val > 0.4:
                worst.append({"Day": day, "Meal": meal, "Complaint Rate": f"{val*100:.0f}%"})
    if worst:
        st.dataframe(pd.DataFrame(worst), use_container_width=True, hide_index=True)
    else:
        st.info("No slots with >40% complaint rate for this aspect.")


def page_priority(recommendations):
    st.markdown('<h1 class="page-header">Priority Action List</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Ranked by: Complaint frequency × Severity × Recurrence. Fix the top ones first.</p>', unsafe_allow_html=True)

    urgency_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    recs = sorted(recommendations, key=lambda x: urgency_order.get(x["urgency"], 9))

    for rec in recs:
        urgency = rec["urgency"]
        css_class = {
            "CRITICAL": "alert-critical",
            "HIGH":     "alert-high",
            "MEDIUM":   "alert-medium",
        }.get(urgency, "alert-medium")

        icon = {"CRITICAL": "🚨", "HIGH": "⚠️", "MEDIUM": "ℹ️", "LOW": "💡"}.get(urgency, "•")

        st.markdown(f"""
        <div class="{css_class}">
            <strong>{icon} [{urgency}] — {rec['aspect']}</strong><br/>
            <span style="font-size:0.9rem;">📌 {rec['finding']}</span><br/>
            <span style="font-size:0.9rem;">📈 {rec['trend_note']}</span><br/>
            <span style="font-size:0.9rem; color:#555;">✅ {rec['recommendation']}</span>
        </div>
        """, unsafe_allow_html=True)


def page_patterns(pattern_df):
    st.markdown('<h1 class="page-header">Recurring Pattern Alerts</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">These are not one-off bad days — these are structural problems happening week after week.</p>', unsafe_allow_html=True)

    if len(pattern_df) == 0:
        st.info("No significant recurring patterns detected in current filtered data.")
        return

    structural = pattern_df[pattern_df["is_structural"] == True]
    monitor    = pattern_df[pattern_df["is_structural"] == False]

    if len(structural) > 0:
        st.error(f"🚨 {len(structural)} STRUCTURAL patterns found — immediate action needed")
        for _, row in structural.iterrows():
            st.markdown(f"""
            <div class="alert-critical">
                <strong>{row['aspect']} — {row['day']} {row['meal']}</strong><br/>
                Appeared in <strong>{row['weeks_appeared']}</strong> separate weeks
                ({row['recurrence_rate']*100:.0f}% of weeks monitored)<br/>
                <em>Root cause investigation required — this is not random.</em>
            </div>
            """, unsafe_allow_html=True)

    if len(monitor) > 0:
        st.warning(f"⚠️ {len(monitor)} patterns to monitor")
        st.dataframe(
            monitor[["aspect", "day", "meal", "weeks_appeared", "recurrence_rate"]],
            use_container_width=True,
            hide_index=True,
        )

    # Recurrence bar chart
    st.markdown("---")
    st.markdown('<div class="section-title">Recurrence Rate by Pattern</div>',
                unsafe_allow_html=True)
    pattern_df["label"] = pattern_df["aspect"] + " — " + pattern_df["day"] + " " + pattern_df["meal"]
    fig = px.bar(
        pattern_df.sort_values("recurrence_rate", ascending=True),
        x="recurrence_rate", y="label", orientation="h",
        color="is_structural",
        color_discrete_map={True: "#EF4444", False: "#F59E0B"},
        labels={"recurrence_rate": "Recurrence Rate", "label": ""},
    )
    fig.update_layout(height=max(300, len(pattern_df) * 35), margin=dict(l=10))
    st.plotly_chart(fig, use_container_width=True)


def page_clusters(cluster_df):
    st.markdown('<h1 class="page-header">Topic Clusters</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">What People Are Actually Complaining About. LDA discovered these complaint themes automatically — no manual labels.</p>', unsafe_allow_html=True)

    if len(cluster_df) == 0:
        st.info("Cluster data not available.")
        return

    if "topic_label" not in cluster_df.columns:
        st.info("Topic labels not found. Re-run run_pipeline.py")
        return

    topic_counts = cluster_df["topic_label"].value_counts().reset_index()
    topic_counts.columns = ["Topic", "Count"]

    col1, col2 = st.columns([1, 1])
    with col1:
        fig = px.bar(topic_counts, x="Count", y="Topic", orientation="h",
                     color="Count", color_continuous_scale="Reds")
        fig.update_layout(height=350, margin=dict(t=10), showlegend=False,
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.pie(topic_counts, values="Count", names="Topic",
                      color_discrete_sequence=px.colors.qualitative.Set3, hole=0.35)
        fig2.update_layout(height=350, margin=dict(t=10))
        st.plotly_chart(fig2, use_container_width=True)

    # Sample reviews per cluster
    st.markdown("---")
    selected_topic = st.selectbox("Browse reviews by topic", topic_counts["Topic"].tolist())
    samples = cluster_df[cluster_df["topic_label"] == selected_topic].head(5)
    for _, row in samples.iterrows():
        st.markdown(f"""
        <div style="background:#f8f9fa; border-radius:8px; padding:10px 14px; margin:6px 0;
                    border-left: 3px solid #4A90D9; font-size:0.9rem;">
            ⭐ {row['rating']}/5 &nbsp;|&nbsp; {row['day_of_week']} {row['meal_type']}<br/>
            {row['review_text']}
        </div>
        """, unsafe_allow_html=True)


def page_browser(df):
    st.markdown('<h1 class="page-header">Review Browser</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Search, filter, and explore individual reviews.</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        search = st.text_input("Search in review text", "")
    with col2:
        sentiment_filter = st.multiselect(
            "Sentiment", ["positive", "neutral", "negative"],
            default=["negative"]
        )
    with col3:
        rating_range = st.slider("Rating range", 1, 5, (1, 3))

    filtered = df.copy()
    if search:
        filtered = filtered[filtered["review_text"].str.contains(search, case=False, na=False)]
    if sentiment_filter:
        filtered = filtered[filtered["overall_sentiment"].isin(sentiment_filter)]
    filtered = filtered[filtered["rating"].between(*rating_range)]

    st.caption(f"Showing {len(filtered):,} reviews")

    display_cols = ["date", "day_of_week", "meal_type", "hostel",
                    "rating", "overall_sentiment", "review_text"]
    st.dataframe(
        filtered[display_cols].sort_values("date", ascending=False),
        use_container_width=True,
        hide_index=True,
        height=500,
    )

def page_submit_review():
    st.markdown('<h1 class="page-header">Submit a Review</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Submit feedback about today\'s meal</p>', unsafe_allow_html=True)

    with st.form("review_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            meal = st.selectbox("Meal", ["Breakfast", "Lunch", "Dinner"])
        with col2:
            day = st.selectbox("Day", ["Monday","Tuesday","Wednesday",
                                        "Thursday","Friday","Saturday","Sunday"])
        with col3:
            hostel = st.selectbox("Hostel", ["H1","H2","H3","H4"])

        rating = st.slider("Rating", 1, 5, 3)
        review_text = st.text_area("Your feedback", placeholder="Write your feedback here...")
        submitted = st.form_submit_button("Submit Review")

    if submitted and review_text.strip():
        new_row = {
            "date": pd.Timestamp.today().strftime("%Y-%m-%d"),
            "day_of_week": day,
            "meal_type": meal,
            "hostel": hostel,
            "review_text": review_text,
            "rating": rating,
            "review_id": int(pd.Timestamp.now().timestamp()),
            "primary_aspects": "manual",
        }
        # Append to CSV
        existing = pd.read_csv("data/mess_reviews.csv")
        updated = pd.concat([existing, pd.DataFrame([new_row])], ignore_index=True)
        updated.to_csv("data/mess_reviews.csv", index=False)
        st.success("✅ Review submitted! Re-run the pipeline to see it in analysis.")
        st.info("Run `python run_pipeline.py` again to include this review in the dashboard.")   


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    # Check if pipeline has been run
    if not os.path.exists("data/analyzed_reviews.csv"):
        st.error("⚠️ Data not found. Please run: `python run_pipeline.py` first.")
        st.code("python run_pipeline.py", language="bash")
        return

    analyzed, priority, patterns, recommendations, heatmap_data, clusters = load_data()
    page, meals, hostels, date_range = sidebar(analyzed)

    if len(date_range) == 2:
        filtered = apply_filters(analyzed, meals, hostels, date_range)
    else:
        filtered = analyzed

    if len(filtered) == 0:
        st.warning("No reviews match current filters. Adjust sidebar filters.")
        return

    if page == "📊 Overview":
        page_overview(filtered, priority)
    elif page == "🗓️ Complaint Heatmap":
        page_heatmap(filtered, heatmap_data)
    elif page == "🎯 Priority Actions":
        page_priority(recommendations)
    elif page == "🚨 Pattern Alerts":
        page_patterns(patterns)
    elif page == "🔍 Topic Clusters":
        page_clusters(clusters)
    elif page == "📝 Review Browser":
        page_browser(filtered)
    elif page == "📝 Review Browser":
        page_browser(filtered)
    elif page == "✍️ Submit Review":
        page_submit_review()


if __name__ == "__main__":
    main()
