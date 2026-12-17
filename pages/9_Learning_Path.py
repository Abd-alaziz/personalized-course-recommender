"""Page 9 — Personalized Learning Path.

Ordered course sequence for one student. Courses become schedulable
once their prerequisites are passed OR scheduled earlier in the same
path; each stage is scored by the existing hybrid engine components.
Path entries are proposals — only enrollment records mark progress.
"""

import pandas as pd
import streamlit as st

from services import learning_path_service as path_svc
from services import recommendation_service as svc
from utils import ui

st.set_page_config(page_title="Learning Path", layout="wide")
ui.inject_theme()
ui.page_header(
    "Personalized Learning Path",
    "An ordered sequence of courses for the selected student. A course "
    "appears once its prerequisites are passed or scheduled earlier in "
    "the path — scores come from the existing hybrid engine.",
)

# --- Student selection -------------------------------------------------------------
labels = svc.student_options()
choice = st.selectbox("Student", labels, index=0)
student_id = svc.student_id_from_label(choice)

plan = path_svc.generate_learning_path(student_id)
summary = svc.student_summary(student_id)

# --- Identity header -----------------------------------------------------------------
st.markdown(
    f"""
    <div class="rec-card" style="border-left-color:{ui.ACCENT};">
        <div class="rec-title" style="font-size:1.15rem;">
            {student_id} — {summary['name']}
        </div>
        <div class="rec-meta">
            {summary['major']} · {summary['academic_level']} ·
            {summary['n_passed']} courses passed ·
            {summary['n_in_progress']} in progress
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

stats = plan["stats"]

# --- Overview cards ---------------------------------------------------------------------
ui.kpi_cards(
    [
        ("Path length", f"{stats['n_path']}", "courses in proposed order"),
        ("Stages", f"{stats['n_stages']}", "prerequisite levels unlocked"),
        ("Prereq links", f"{stats['n_scheduled_prerequisite_edges']}",
         "dependencies resolved inside the path"),
        ("Blocked", f"{stats['n_unavailable']}",
         "courses that can never be scheduled"),
    ]
)

st.markdown("---")

# --- Ordered path -------------------------------------------------------------------------
ui.section_label("Proposed learning path")
st.caption(
    "Stage 1 courses are exactly the current hybrid recommendations. "
    "Later stages contain courses that become eligible only after "
    "earlier path courses are completed — their scores are projections "
    "under that assumption."
)

if plan["status"] == "empty":
    ui.empty_state(plan["status_reason"], icon="🛤️")
else:
    for entry in plan["path"]:
        prereq_bits = []
        for p in entry["prerequisites"]:
            if p["status"] == "passed":
                prereq_bits.append(
                    f'<span class="algo-chip">{p["course_id"]} ✓ passed</span>'
                )
            elif p["status"] == "scheduled":
                prereq_bits.append(
                    f'<span class="algo-chip">{p["course_id"]} → #{p["path_position"]}</span>'
                )
        prereq_html = " ".join(prereq_bits) if prereq_bits else (
            '<span class="algo-chip">no prerequisites</span>'
        )
        algos = " ".join(
            f'<span class="algo-chip">{a}</span>'
            for a in ui.parse_algorithm_list(entry["contributing_algorithms"])
        )
        stage_badge = (
            '<span class="algo-chip" style="background:#FEF3C7;">'
            f'stage {entry["stage"]}</span>'
        )
        ui.info_card(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <span class="rec-title">#{entry['position']} {entry['course_id']} — {entry['course_name']}</span>
                    <span class="rec-meta"> &nbsp;{stage_badge} {algos}</span>
                </div>
                <div>{ui.score_pill(entry['final_score'])}</div>
            </div>
            <div class="rec-meta" style="margin-top:0.3rem;">
                {entry['difficulty'] or '—'} · {entry['category'] or '—'} ·
                rank {entry['rank_in_stage']} in stage {entry['stage']}
            </div>
            <div class="rec-meta" style="margin-top:0.2rem;">
                Prerequisites: {prereq_html}
            </div>
            <div class="rec-meta" style="margin-top:0.2rem;">{entry['reason']}</div>
            """
        )

# --- In progress / progress tracking ------------------------------------------------------
st.markdown("---")
ui.section_label("Progress tracking")
st.caption(
    "Only real enrollment records count as progress — appearing in the "
    "path never marks a course complete."
)
if plan["in_progress"]:
    ip_df = pd.DataFrame(plan["in_progress"])
    ui.dataframe_with_index_hidden(
        ip_df[["course_id", "course_name", "category", "difficulty"]]
        .rename(columns={
            "course_id": "ID", "course_name": "Course",
            "category": "Category", "difficulty": "Difficulty",
        }),
        use_container_width=True, hide_index=True,
    )
    st.progress(
        min(summary["n_finished"] / max(summary["n_attempted"], 1), 1.0),
        text=f"Transcript completion — {summary['n_finished']}/"
             f"{summary['n_attempted']} enrollments finished",
    )
else:
    ui.empty_state("No courses currently in progress.")

# --- Unavailable courses --------------------------------------------------------------------
if plan["unavailable"]:
    st.markdown("---")
    ui.section_label("Courses that cannot be scheduled")
    st.caption(
        "These catalog courses remain unreachable: a prerequisite was "
        "attempted but not passed, references a missing course, or forms "
        "a cycle."
    )
    unavail_rows = []
    for u in plan["unavailable"]:
        unmet_names = "; ".join(
            p["course_name"] for p in u["unmet_prerequisites"]
        )
        unavail_rows.append(
            {
                "ID": u["course_id"],
                "Course": u["course_name"],
                "Block reason": u["block_reason_label"],
                "Unmet prerequisites": unmet_names or "—",
            }
        )
    ui.dataframe_with_index_hidden(
        pd.DataFrame(unavail_rows),
        use_container_width=True, hide_index=True,
    )

# --- Quick navigation -------------------------------------------------------------------------
st.markdown("---")
ui.section_label("Quick navigation")
n1, n2 = st.columns(2)
with n1:
    st.page_link("pages/8_Student_Dashboard.py", label="📊 Student dashboard")
    st.page_link("pages/3_Recommendations.py", label="🎯 Recommendations")
with n2:
    st.page_link("pages/2_Student_Profile.py", label="👤 Student profile")
    st.page_link("pages/5_Algorithm_Evaluation.py", label="📈 Evaluation results")
