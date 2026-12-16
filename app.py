"""
Streamlit entry point — application home / system overview.

Shows live dataset KPIs and a guided tour of the six pages. All data
comes through services/recommendation_service.py so nothing here touches
the mining code directly.
"""

import pandas as pd
import streamlit as st

import config
from services import recommendation_service as svc
from utils import ui

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ui.inject_theme()
ui.page_header(
    config.APP_TITLE,
    "Personalized course recommendations powered by association rule "
    "mining, collaborative filtering, and profile matching.",
)

frames = svc.load_frames()
students = frames["students"]
courses = frames["courses"]
enrollments = frames["enrollments"]
activity = frames["activity"]

finished = enrollments[enrollments["completed"] == 1]
passed = finished[finished["grade"].isin(config.PASSING_GRADES)]

ui.kpi_cards(
    [
        ("Students", f"{len(students):,}", "synthetic learner profiles"),
        ("Courses", f"{len(courses):,}", f"{courses['category'].nunique()} categories"),
        ("Enrollments", f"{len(enrollments):,}", f"{len(finished):,} finished"),
        ("Passed courses", f"{len(passed):,}", "prerequisite-unlocking attempts"),
        ("Engagement rows", f"{len(activity):,}", "time-spent & engagement logs"),
    ]
)

st.markdown("---")

col_intro, col_stack = st.columns([3, 2])
with col_intro:
    st.subheader("How it works")
    st.markdown(
        """
The engine fuses **three recommendation signals** into one ranked list:

| Signal | What it captures | Weight |
|---|---|---|
| **Collaborative Filtering** | Grade-point similarity between students (cosine over course vectors) | 40% |
| **Association Rules** | "Students who passed X also passed Y" (Apriori / FP-Growth) | 35% |
| **Profile Matching** | Interests, major, academic level, difficulty fit, performance, engagement | 25% |

Missing signals gracefully renormalize weights, so cold-start students
still receive profile-based recommendations. Every suggestion is filtered
by **prerequisites** (must be passed) and **attempt history** (never
re-recommended).
"""
    )
with col_stack:
    st.subheader("Dataset snapshot")
    level_counts = students["academic_level"].value_counts().reindex(
        sorted(students["academic_level"].unique())
    )
    st.bar_chart(level_counts.rename("students"))
    st.caption("Students by academic level")

st.markdown("---")

st.subheader("Explore the system")
c1, c2, c3 = st.columns(3)
with c1:
    st.page_link("pages/1_Dashboard.py", label="📊 Student Dashboard", icon=None)
    st.page_link("pages/3_Recommendations.py", label="🎯 Recommendations")
with c2:
    st.page_link("pages/2_Student_Profile.py", label="👤 Student Profile")
    st.page_link("pages/4_Data_Mining_Analysis.py", label="⛏️ Data Mining Analysis")
with c3:
    st.page_link("pages/5_Algorithm_Evaluation.py", label="📈 Model Evaluation")
    st.page_link("pages/6_Admin.py", label="🛠️ Admin / System")

st.caption(
    f"Config: seed {config.RANDOM_SEED} · hybrid weights "
    f"{config.HYBRID_WEIGHTS} · rule miner `{config.HYBRID_RULE_MINER}` "
    f"@ support {config.HYBRID_ASSOCIATION_MIN_SUPPORT}"
)
