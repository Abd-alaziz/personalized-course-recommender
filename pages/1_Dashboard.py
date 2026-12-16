"""Page 1 — Student Dashboard: per-student overview + top recommendations."""

import streamlit as st

from services import recommendation_service as svc
from utils import ui

st.set_page_config(page_title="Student Dashboard", layout="wide")
ui.inject_theme()
ui.page_header(
    "Student Dashboard",
    "Pick a student to see their academic snapshot and top hybrid picks.",
)

frames = svc.load_frames()
labels = svc.student_options()
choice = st.selectbox(
    "Student",
    labels,
    index=0,
    help="Search by typing the student ID (e.g. S001).",
)
student_id = svc.student_id_from_label(choice)

summary = svc.student_summary(student_id)
recs = svc.hybrid_recommendations(student_id)

ui.kpi_cards(
    [
        ("Major", summary["major"], summary["academic_level"]),
        ("Courses passed", f"{summary['n_passed']}", f"{summary['n_attempted']} attempted total"),
        ("In progress", f"{summary['n_in_progress']}", "currently enrolled"),
        ("Avg grade (pts)", f"{summary['avg_grade']:.2f}" if summary["avg_grade"] is not None else "—", "A=4 … F=0"),
        ("Recommendations", f"{summary['n_recommendations']}", "legal, hybrid-ranked"),
    ]
)

st.markdown("---")
col_a, col_b = st.columns(2)

with col_a:
    ui.section_label("Declared interests")
    st.markdown(ui.chip_list(summary["interests"]) or "—", unsafe_allow_html=True)
    ui.section_label("Engagement")
    if summary["avg_engagement"] is not None:
        st.metric("Average engagement score", f"{summary['avg_engagement']:.1f}", help="Mean across all logged activity")
    else:
        st.caption("No activity logged yet.")

with col_b:
    ui.section_label("Top recommendation")
    if recs.empty:
        ui.empty_state(
            "No legal recommendations — every remaining course is either "
            "attempted or has unmet prerequisites."
        )
    else:
        top = recs.iloc[0]
        courses = frames["courses"].set_index("course_id")
        name = courses.loc[top["course_id"], "course_name"]
        st.markdown(
            f"""
            <div class="rec-card">
                <div class="rec-title">{top['course_id']} — {name}</div>
                <div class="rec-meta">
                    Final score {ui.score_pill(top['final_score'])} ·
                    rank #{int(top['rank'])}
                </div>
                <div class="rec-meta" style="margin-top:0.4rem;">
                    {top['explanation']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.page_link(
            "pages/3_Recommendations.py",
            label="See all recommendations →",
        )

# Interest → aligned course categories (drives profile matching)
try:
    from data_generation.catalog import INTEREST_CATEGORIES
except Exception:
    INTEREST_CATEGORIES = {}
if INTEREST_CATEGORIES and summary["interests"]:
    st.markdown("---")
    ui.section_label("Interest-aligned course categories")
    chips = []
    for interest in summary["interests"]:
        cats = sorted(INTEREST_CATEGORIES.get(interest, ()))
        chips.append(f"{interest}: {', '.join(cats) if cats else '—'}")
    st.markdown(ui.chip_list(chips), unsafe_allow_html=True)
