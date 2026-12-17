"""Page 7 — Add New Student: profile form → CSV persistence → recommendations."""

import pandas as pd
import streamlit as st

import config
from data_generation.catalog import INTERESTS, MAJOR_PRIMARY_INTERESTS, MAJORS
from services import recommendation_service as svc
from services import student_service as stud
from utils import helpers, ui

st.set_page_config(page_title="Add New Student", layout="wide")
ui.inject_theme()
ui.page_header(
    "Add New Student",
    "Create a student profile, persist it to the CSV dataset, and get "
    "personalized hybrid recommendations immediately.",
)

frames = svc.load_frames()
courses = frames["courses"]
existing_ids = svc.student_ids()

st.warning(
    "New students are appended to the CSV files in `data/`. On platforms "
    "with an ephemeral filesystem (e.g. cloud deploys) these changes may "
    "not survive restarts — export or re-run the generator to restore "
    "the original synthetic dataset.",
)

# --- Course label helpers -------------------------------------------------------
course_label = {
    f"{r.course_id} — {r.course_name}": r.course_id
    for r in courses.itertuples(index=False)
}
course_names = dict(zip(courses["course_id"], courses["course_name"]))
all_labels = list(course_label)

# --- Form ------------------------------------------------------------------------
with st.form("new_student_form"):
    st.subheader("Identity")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sid = st.text_input(
            "Student ID",
            value=stud.next_student_id(existing_ids),
            help="Must be unique. Letters, digits, '-' or '_'.",
        )
    with c2:
        name = st.text_input("Full name")
    with c3:
        major = st.selectbox("Major", list(MAJORS), key="ns_major")
    with c4:
        level = st.selectbox("Academic level", list(stud.VALID_LEVELS))

    st.subheader("Interests")
    default_interests = list(MAJOR_PRIMARY_INTERESTS.get(major, ()))
    interests = st.multiselect(
        "Declared interests",
        list(INTERESTS),
        default=default_interests,
        key=f"ns_interests_{major}",
        help="Changing the major resets this list to that major's primary interests.",
    )

    st.subheader("Completed courses (with grades)")
    st.caption(
        "Courses the student has already finished. Each gets a grade and "
        "optional activity telemetry used by profile matching."
    )
    completed_labels = st.multiselect(
        "Completed courses",
        all_labels,
        max_selections=15,
        key="ns_completed",
        placeholder="Select courses…",
    )
    completed_entries: list[dict] = []
    for label in completed_labels:
        cid = course_label[label]
        with st.container(border=True):
            g1, g2, g3, g4, g5 = st.columns([3, 1.4, 1.4, 1.4, 1.2])
            g1.markdown(f"**{label}**")
            grade = g2.selectbox("Grade", list(stud.VALID_GRADES), index=1, key=f"g_{cid}")
            eng = g3.number_input("Engagement", 0.0, 100.0, 75.0, 1.0, key=f"e_{cid}")
            tsp = g4.number_input("Time (min)", 0.0, 600.0, 30.0, 1.0, key=f"t_{cid}")
            lec = g5.number_input("Lectures", 0, 50, 10, 1, key=f"l_{cid}")
            completed_entries.append(
                {
                    "course_id": cid,
                    "grade": grade,
                    "engagement_score": float(eng),
                    "time_spent": float(tsp),
                    "lectures_watched": int(lec),
                }
            )

    st.subheader("In-progress courses (optional)")
    remaining_labels = [l for l in all_labels if l not in set(completed_labels)]
    in_progress_labels = st.multiselect(
        "Currently enrolled",
        remaining_labels,
        max_selections=10,
        key="ns_inprogress",
        placeholder="Courses being taken right now…",
    )
    in_progress_ids = [course_label[l] for l in in_progress_labels]

    submitted = st.form_submit_button("Create student & get recommendations", type="primary")

def _render_results(sid, name, major, level, interests, completed_entries, in_progress_ids):
    """Persist the student, refresh caches, render recommendations."""
    # --- Validate & persist ------------------------------------------------------------
    try:
        result = stud.create_student(
            student_id=sid,
            name=name,
            major=major,
            academic_level=level,
            interests=interests,
            completed_courses=completed_entries,
            in_progress_courses=in_progress_ids,
        )
    except ValueError as exc:
        st.error(f"Could not create student: {exc}")
        return

    for warning in result["warnings"]:
        st.warning(warning)

    st.success(
        f"Created **{result['student_id']} — {result['name']}** "
        f"({result['n_completed']} completed, {result['n_in_progress']} in progress)."
    )

    # --- Refresh caches & generate recommendations ---------------------------------------
    with st.spinner("Rebuilding recommendation engine with the new student…"):
        svc.refresh_all_caches()
        recs = svc.hybrid_recommendations(result["student_id"])

    summary = svc.student_summary(result["student_id"])

    ui.kpi_cards(
        [
            ("Student", result["student_id"], result["name"]),
            ("Major / Level", result["major"], result["academic_level"]),
            ("Courses passed", f"{summary['n_passed']}", f"{summary['n_attempted']} attempted"),
            ("Legal candidates", f"{summary['n_recommendations']}", "after prereq + attempt filter"),
        ]
    )

    st.markdown("---")
    ui.section_label("Personalized recommendations (Hybrid Engine)")

    if recs.empty:
        ui.empty_state(
            "No eligible courses remain — every catalog course is either "
            "attempted or has unmet prerequisites. Try removing some completed "
            "courses or check prerequisite consistency.",
            icon="🚫",
        )
        return

    meta = courses.set_index("course_id")
    for _, row in recs.head(config.TOP_N_RECOMMENDATIONS).iterrows():
        cid = row["course_id"]
        cname = meta.loc[cid, "course_name"] if cid in meta.index else cid
        cat = meta.loc[cid, "category"] if cid in meta.index else ""
        diff = meta.loc[cid, "difficulty"] if cid in meta.index else ""
        algos = " ".join(
            f'<span class="algo-chip">{a}</span>'
            for a in ui.parse_algorithm_list(row["contributing_algorithms"])
        )
        ui.info_card(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                <div>
                    <div class="rec-title">#{int(row['rank'])} · {cid} — {cname}</div>
                    <div class="rec-meta">{cat} · {diff} · signals: {algos}</div>
                </div>
                <div>{ui.score_pill(row['final_score'])}</div>
            </div>
            <div class="rec-meta" style="margin-top:0.45rem;">{row['explanation']}</div>
            """
        )
        with st.expander(f"Score breakdown — {cid}", expanded=False):
            b1, b2, b3 = st.columns(3)
            b1.metric(
                "CF (0–4)", f"{row['cf_score']:.2f}",
                help="Unavailable → profile/rules carry the score"
                if row["cf_score"] == 0 else "Similarity-weighted neighbor grades",
            )
            b2.metric("Profile (0–100)", f"{row['profile_score']:.1f}")
            b3.metric("Association (0–1)", f"{row['association_score']:.3f}")

    st.caption(
        "Recommendations respect prerequisites (passed courses only) and exclude "
        "every attempted course. Collaborative filtering activates automatically "
        "once the student has enough finished courses."
    )


if not submitted:
    st.info(
        "Fill in the form and submit. Recommendations are generated by the "
        "existing Hybrid Engine — no new algorithm is involved."
    )
else:
    _render_results(sid, name, major, level, interests, completed_entries, in_progress_ids)
