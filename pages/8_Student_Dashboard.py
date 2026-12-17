"""Page 8 — Personalized Student Dashboard.

Per-student academic overview: summary cards, transcript progress,
enrollment-status donut, recent learning activity, top hybrid picks,
and quick navigation. All metrics derive from the existing CSVs via
the service layer — nothing is invented.
"""

import pandas as pd
import streamlit as st

import config
from services import recommendation_service as svc
from utils import explanation_view, ui, visualizations as viz

st.set_page_config(page_title="Student Dashboard", layout="wide")
ui.inject_theme()
ui.page_header(
    "Student Dashboard",
    "A personalized academic overview — progress, activity, and top picks "
    "for the selected student.",
)

frames = svc.load_frames()
courses = frames["courses"]

# --- Student selection -------------------------------------------------------------
labels = svc.student_options()
choice = st.selectbox("Student", labels, index=0)
student_id = svc.student_id_from_label(choice)

row = frames["students"].loc[
    frames["students"]["student_id"] == student_id
].iloc[0]
summary = svc.student_summary(student_id)
progress = svc.academic_progress(student_id)
recs = svc.hybrid_recommendations(student_id)
activity = svc.student_activity(student_id)

# --- Identity header -----------------------------------------------------------------
st.markdown(
    f"""
    <div class="rec-card" style="border-left-color:{ui.ACCENT};">
        <div class="rec-title" style="font-size:1.15rem;">
            {student_id} — {row['name']}
        </div>
        <div class="rec-meta">
            {row['major']} · {row['academic_level']} ·
            interests: {ui.chip_list(summary['interests'])}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Summary cards ---------------------------------------------------------------------
ui.kpi_cards(
    [
        ("Completed courses", f"{summary['n_finished']}",
         f"{summary['n_passed']} passed · {progress['failed']} failed"),
        ("In progress", f"{summary['n_in_progress']}", "currently enrolled"),
        ("Avg grade", f"{summary['avg_grade']:.2f}" if summary["avg_grade"] is not None else "—",
         "grade points, A=4 … F=0"),
        ("Recommendations", f"{summary['n_recommendations']}",
         "legal hybrid-ranked courses"),
    ]
)

st.markdown("---")

# --- Academic progress ------------------------------------------------------------------
ui.section_label("Academic progress")
st.caption(
    "Progress is computed only from enrollment records — no degree "
    "requirements or credit totals are assumed."
)
p1, p2 = st.columns(2)
with p1:
    st.progress(
        min(progress["completion_rate"], 1.0),
        text=f"Transcript completion — {progress['completion_rate']:.0%} "
             f"({progress['finished']}/{progress['attempted']} enrollments finished)",
    )
    st.caption("finished ÷ attempted enrollments")
with p2:
    st.progress(
        min(progress["pass_rate"], 1.0),
        text=f"Pass rate — {progress['pass_rate']:.0%} "
             f"({progress['passed']}/{progress['finished']} finished courses passed)",
    )
    st.caption("passed (A–D) ÷ finished enrollments")

c_status, c_activity = st.columns([1, 2])
with c_status:
    status_df = pd.DataFrame(
        {
            "status": ["Passed", "Failed", "In progress"],
            "count": [progress["passed"], progress["failed"], progress["in_progress"]],
        }
    )
    if status_df["count"].sum() > 0:
        viz.donut_chart(
            status_df["status"].tolist(), status_df["count"].tolist(),
            title="Enrollment status",
        )
    else:
        ui.empty_state("No enrollments yet.")

# --- Learning activity --------------------------------------------------------------------
with c_activity:
    ui.section_label("Recent learning activity")
    st.caption(
        "Ordered by enrollment date (activity rows carry no timestamp of "
        "their own)."
    )
    if activity.empty:
        ui.empty_state("No learning activity recorded for this student.")
    else:
        view = activity.head(8).copy()
        view["engagement_score"] = view["engagement_score"].round(1)
        view["time_spent"] = view["time_spent"].round(1)
        view["enrollment_date"] = pd.to_datetime(
            view["enrollment_date"]
        ).dt.strftime("%Y-%m-%d")
        ui.dataframe_with_index_hidden(
            view.rename(columns={
                "enrollment_date": "Enrolled", "course_id": "ID",
                "course_name": "Course", "category": "Category",
                "time_spent": "Time (min)", "lectures_watched": "Lectures",
                "engagement_score": "Engagement",
            }),
            use_container_width=True, hide_index=True,
        )
        if len(activity) > 8:
            st.caption(f"Showing 8 of {len(activity)} activity records.")

# --- Top recommendations ---------------------------------------------------------------------
st.markdown("---")
ui.section_label("Top recommendations")
if recs.empty:
    ui.empty_state(
        "No legal recommendations — all remaining courses are attempted "
        "or have unmet prerequisites.",
        icon="🚫",
    )
else:
    meta = courses.set_index("course_id")
    for _, row in recs.head(5).iterrows():
        cid = row["course_id"]
        cname = meta.loc[cid, "course_name"] if cid in meta.index else cid
        algos = " ".join(
            f'<span class="algo-chip">{a}</span>'
            for a in ui.parse_algorithm_list(row["contributing_algorithms"])
        )
        ui.info_card(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <span class="rec-title">#{int(row['rank'])} {cid} — {cname}</span>
                    <span class="rec-meta"> &nbsp;{algos}</span>
                </div>
                <div>{ui.score_pill(row['final_score'])}</div>
            </div>
            <div class="rec-meta" style="margin-top:0.3rem;">{row['explanation']}</div>
            """
        )
        explanation_view.show_explanation(student_id, cid, compact=True)

# --- Quick navigation -------------------------------------------------------------------------
st.markdown("---")
ui.section_label("Quick navigation")
n1, n2 = st.columns(2)
with n1:
    st.page_link("pages/2_Student_Profile.py", label="👤 Full student profile & transcript")
    st.page_link("pages/3_Recommendations.py", label="🎯 All recommendations & filters")
with n2:
    st.page_link("pages/4_Data_Mining_Analysis.py", label="⛏️ Association rule mining")
    st.page_link("pages/5_Algorithm_Evaluation.py", label="📈 Model evaluation results")

st.caption(
    f"Quick links open the shared pages — re-select **{student_id}** there "
    "to see the same student's data."
)
