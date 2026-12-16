"""Page 2 — Student Profile: academics, transcript, engagement, what-if preview."""

import pandas as pd
import streamlit as st

import config
from data_generation.catalog import INTERESTS, MAJORS
from services import recommendation_service as svc
from utils import ui, visualizations as viz

st.set_page_config(page_title="Student Profile", layout="wide")
ui.inject_theme()
ui.page_header(
    "Student Profile",
    "Academic record, engagement signals, and a safe what-if interest preview.",
)

frames = svc.load_frames()
labels = svc.student_options()
choice = st.selectbox("Student", labels, index=0)
student_id = svc.student_id_from_label(choice)
summary = svc.student_summary(student_id)
row = frames["students"].loc[
    frames["students"]["student_id"] == student_id
].iloc[0]

# --- Academic info -------------------------------------------------------------
ui.section_label("Academic information")
info_cols = st.columns(4)
info_cols[0].metric("Student", f"{student_id}")
info_cols[1].metric("Name", row["name"])
info_cols[2].metric("Major", row["major"])
info_cols[3].metric("Level", row["academic_level"])

st.markdown(
    f"**Declared interests:** {ui.chip_list(summary['interests'])}",
    unsafe_allow_html=True,
)

# --- Transcript ------------------------------------------------------------------
ui.section_label("Course history (finished enrollments)")
transcript = svc.transcript(student_id)
if transcript.empty:
    ui.empty_state("No finished courses yet — this is a cold-start student.")
else:
    view = transcript[
        ["course_id", "course_name", "category", "difficulty", "grade",
         "enrollment_date", "engagement_score", "passed"]
    ].copy()
    view["grade"] = view["grade"].map(
        lambda g: f"{g} ({config.CF_GRADE_SCALE.get(g, 0):.0f} pts)"
    )
    view["engagement_score"] = view["engagement_score"].round(1)
    view["passed"] = view["passed"].map(
        lambda p: "✅" if p else "❌"
    )
    ui.dataframe_with_index_hidden(
        view.rename(columns={
            "course_id": "ID", "course_name": "Course", "category": "Category",
            "difficulty": "Difficulty", "grade": "Grade",
            "enrollment_date": "Completed", "engagement_score": "Engagement",
            "passed": "Result",
        }),
        use_container_width=True, hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        grade_counts = transcript["grade"].value_counts().reindex(
            list(config.CF_GRADE_SCALE), fill_value=0
        )
        viz.bar_chart(
            grade_counts.rename_axis("grade").reset_index(name="count"),
            x="grade", y="count", title="Grade distribution",
        )
    with c2:
        cat_eng = (
            transcript.groupby("category")["engagement_score"]
            .mean().sort_values(ascending=False).head(8)
            .rename_axis("category").reset_index(name="mean_engagement")
        )
        if not cat_eng.empty:
            viz.bar_chart(
                cat_eng, x="category", y="mean_engagement",
                title="Avg engagement by category", horizontal=True,
            )

# --- Current enrollments ---------------------------------------------------------
current = svc.current_enrollments(student_id)
if not current.empty:
    st.markdown("---")
    ui.section_label("Currently enrolled (in progress)")
    ui.dataframe_with_index_hidden(
        current[["course_id", "course_name", "category", "difficulty", "enrollment_date"]],
        use_container_width=True, hide_index=True,
    )

# --- What-if preview ---------------------------------------------------------------
st.markdown("---")
ui.section_label("What-if interest preview (does not modify the dataset)")
st.caption(
    "Adjust interests/major to see how profile-match scores would change. "
    "This is a read-only simulation — generated CSVs are never written."
)
with st.expander("Edit hypothetical profile", expanded=False):
    w1, w2 = st.columns(2)
    with w1:
        hypo_interests = st.multiselect(
            "Interests", list(INTERESTS), default=summary["interests"]
        )
    with w2:
        hypo_major = st.selectbox("Major", list(MAJORS), index=list(MAJORS).index(row["major"]) if row["major"] in MAJORS else 0)
    if st.button("Preview recommendations", type="primary"):
        preview = svc.profile_preview_recommendations(
            student_id, tuple(hypo_interests), hypo_major
        )
        if preview.empty:
            ui.empty_state("No legal candidates under this profile.")
        else:
            names = svc.course_details(preview["course_id"].tolist())[
                ["course_id", "course_name"]
            ]
            merged = preview.merge(names, on="course_id", how="left")
            ui.dataframe_with_index_hidden(
                merged[["course_id", "course_name", "score", "rank",
                        "interest_match", "major_match", "level_difficulty_fit",
                        "performance_fit", "engagement_fit"]].head(15),
                use_container_width=True, hide_index=True,
            )
