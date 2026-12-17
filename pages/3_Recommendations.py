"""Page 3 — Course Recommendations: hybrid engine output with explanations."""

import pandas as pd
import streamlit as st

import config
from services import recommendation_service as svc
from utils import explanation_view, ui

st.set_page_config(page_title="Course Recommendations", layout="wide")
ui.inject_theme()
ui.page_header(
    "Course Recommendations",
    "Hybrid engine: collaborative filtering + association rules + profile "
    "matching, fused with renormalized weights. Every suggestion satisfies "
    "prerequisites and has never been attempted.",
)

frames = svc.load_frames()
courses = frames["courses"]

# --- Student selector -------------------------------------------------------
labels = svc.student_options()
choice = st.selectbox("Student", labels, index=0)
student_id = svc.student_id_from_label(choice)

recs = svc.hybrid_recommendations(student_id)

if recs.empty:
    ui.empty_state(
        f"{student_id} has no legal recommendations — all remaining courses "
        "are attempted or have unmet prerequisites.",
        icon="🚫",
    )
    st.stop()

# --- Filters ----------------------------------------------------------------
ui.section_label("Filters")
f1, f2, f3, f4 = st.columns(4)
with f1:
    search = st.text_input("Search course", placeholder="name or ID…")
with f2:
    categories = sorted(courses["category"].unique())
    sel_cats = st.multiselect("Category", categories, default=[])
with f3:
    difficulties = sorted(courses["difficulty"].unique())
    sel_diff = st.multiselect("Difficulty", difficulties, default=[])
with f4:
    sort_by = st.selectbox(
        "Sort by",
        ["Final score", "Profile score", "CF score", "Association score", "Course ID"],
    )

min_score = st.slider("Minimum final score", 0.0, 100.0, 0.0, 1.0)
max_items = st.slider("Show top N", 5, 40, config.TOP_N_RECOMMENDATIONS)

# --- Merge course metadata ---------------------------------------------------
meta = courses[["course_id", "course_name", "category", "difficulty", "description"]]
view = recs.merge(meta, on="course_id", how="left")
view["prerequisites"] = [
    "; ".join(svc.prerequisite_names(cid)) or "None"
    for cid in view["course_id"]
]

# --- Apply filters ------------------------------------------------------------
mask = view["final_score"] >= min_score
if search:
    q = search.lower()
    mask &= view["course_name"].str.lower().str.contains(q, na=False) | view[
        "course_id"
    ].str.lower().str.contains(q, na=False)
if sel_cats:
    mask &= view["category"].isin(sel_cats)
if sel_diff:
    mask &= view["difficulty"].isin(sel_diff)
view = view[mask].copy()

sort_col = {
    "Final score": "final_score",
    "Profile score": "profile_score",
    "CF score": "cf_score",
    "Association score": "association_score",
    "Course ID": "course_id",
}[sort_by]
view = view.sort_values(sort_col, ascending=(sort_by == "Course ID")).head(max_items)

st.caption(
    f"{len(view)} recommendation(s) for **{student_id}** after filters "
    f"(of {len(recs)} legal candidates)."
)

if view.empty:
    ui.empty_state("No recommendations match the current filters.")
    st.stop()

# --- Render cards --------------------------------------------------------------
ALGO_LABELS = {
    "collaborative_filtering": "CF",
    "association_rules": "Rules",
    "profile_matching": "Profile",
}

for _, row in view.iterrows():
    algo_names = str(row["contributing_algorithms"])
    chips = " ".join(
        f'<span class="algo-chip">{ALGO_LABELS.get(a, a)}</span>'
        for a in ui.parse_algorithm_list(algo_names)
    )
    prereq_text = row["prerequisites"]
    ui.info_card(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:flex-start;">
            <div>
                <div class="rec-title">#{int(row['rank'])} · {row['course_id']} — {row['course_name']}</div>
                <div class="rec-meta">
                    {row['category']} · {row['difficulty']} ·
                    signals: {chips}
                </div>
            </div>
            <div>{ui.score_pill(row['final_score'])}</div>
        </div>
        <div class="rec-meta" style="margin-top:0.45rem;">{row['explanation']}</div>
        <div class="rec-meta" style="margin-top:0.3rem;">
            Prerequisites: {prereq_text if prereq_text != 'None' else '<i>none</i>'}
        </div>
        """
    )
    with st.expander(f"Score breakdown — {row['course_id']}", expanded=False):
        b1, b2, b3 = st.columns(3)
        b1.metric("CF (0–4 pts)", f"{row['cf_score']:.2f}", help="Similarity-weighted neighbor grade points")
        b2.metric("Profile (0–100)", f"{row['profile_score']:.1f}", help="Interest/major/level/performance/engagement fit")
        b3.metric("Association (0–1)", f"{row['association_score']:.3f}", help="Best satisfied rule: confidence·lift/(lift+1)·support")
        st.markdown(f"**Description:** {row['description']}")
    explanation_view.show_explanation(student_id, row["course_id"])

# --- Algorithm comparison tab ---------------------------------------------------
st.markdown("---")
with st.expander("Compare individual algorithm outputs for this student", expanded=False):
    tab_cf, tab_pm, tab_hyb = st.tabs(["Collaborative Filtering", "Profile Matching", "Hybrid (full)"])
    with tab_cf:
        cf = svc.cf_recommendations(student_id)
        if cf.empty:
            ui.empty_state("CF produced no recommendations (cold start or no similar students).")
        else:
            ui.dataframe_with_index_hidden(cf.head(15))
    with tab_pm:
        pm = svc.profile_recommendations(student_id)
        if pm.empty:
            ui.empty_state("Profile matching produced no recommendations.")
        else:
            ui.dataframe_with_index_hidden(pm.head(15))
    with tab_hyb:
        ui.dataframe_with_index_hidden(
            recs[["course_id", "final_score", "rank", "cf_score", "profile_score", "association_score"]].head(15)
        )
