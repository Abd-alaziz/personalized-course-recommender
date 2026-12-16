"""Page 6 — Admin / System Overview: dataset health, config, pipeline status."""

import pandas as pd
import streamlit as st

import config
from services import recommendation_service as svc
from utils import ui, visualizations as viz

st.set_page_config(page_title="Admin — System Overview", layout="wide")
ui.inject_theme()
ui.page_header(
    "Admin / System Overview",
    "Dataset health, configuration summary, and pipeline status.",
)

frames = svc.load_frames()
students = frames["students"]
courses = frames["courses"]
enrollments = frames["enrollments"]
activity = frames["activity"]

# --- Dataset KPIs ---------------------------------------------------------------------
finished = enrollments[enrollments["completed"] == 1]
passed = finished[finished["grade"].isin(config.PASSING_GRADES)]
ui.kpi_cards(
    [
        ("Students", f"{len(students):,}", f"seed {config.RANDOM_SEED}"),
        ("Courses", f"{len(courses):,}", f"{courses['category'].nunique()} categories"),
        ("Enrollments", f"{len(enrollments):,}", f"{enrollments['student_id'].nunique()} students active"),
        ("Finished", f"{len(finished):,}", f"{len(passed):,} passed ({len(passed)/max(len(finished),1):.0%})"),
        ("Activity rows", f"{len(activity):,}", "engagement telemetry"),
    ]
)

st.markdown("---")
c1, c2 = st.columns(2)
with c1:
    ui.section_label("Courses by category")
    cat_counts = courses["category"].value_counts()
    viz.donut_chart(cat_counts.index.tolist(), cat_counts.tolist(),
                    title="Course catalog")
with c2:
    ui.section_label("Students by major")
    major_counts = students["major"].value_counts()
    viz.bar_chart(
        major_counts.rename_axis("major").reset_index(name="students"),
        x="major", y="students", title="Enrollment by major", horizontal=True,
    )

st.markdown("---")
c3, c4 = st.columns(2)
with c3:
    ui.section_label("Difficulty distribution")
    diff_counts = courses["difficulty"].value_counts()
    viz.donut_chart(diff_counts.index.tolist(), diff_counts.tolist(),
                    title="Course difficulty")
with c4:
    ui.section_label("Engagement score")
    eng = activity["engagement_score"]
    st.metric("Mean engagement", f"{eng.mean():.1f}",
              help="0–100 scale across all logged activity")
    st.metric("Median time spent (min)", f"{activity['time_spent'].median():.0f}")

# --- Data health checks -------------------------------------------------------------------
st.markdown("---")
ui.section_label("Data health checks")
checks = []

def check(name: str, ok: bool, detail: str) -> None:
    dot = "🟢" if ok else "🔴"
    checks.append(f"{dot} **{name}** — {detail}")

# Referential integrity
orphan_enroll = (~enrollments["student_id"].isin(students["student_id"])).sum()
orphan_course = (~enrollments["course_id"].isin(courses["course_id"])).sum()
check("Enrollment→student FK", orphan_enroll == 0, f"{orphan_enroll} orphans")
check("Enrollment→course FK", orphan_course == 0, f"{orphan_course} orphans")

# Prerequisite map sanity
from utils import helpers
prereq_map = helpers.build_prerequisite_map(courses)
check("Prerequisite map built", len(prereq_map) == len(courses),
      f"{len(prereq_map)} courses mapped")

# Duplicate keys
check("Unique student_id", students["student_id"].is_unique,
      f"{students['student_id'].nunique()} unique")
check("Unique course_id", courses["course_id"].is_unique,
      f"{courses['course_id'].nunique()} unique")
check("Unique enrollment_id", enrollments["enrollment_id"].is_unique,
      f"{enrollments['enrollment_id'].nunique()} unique")

for line in checks:
    st.markdown(line)

# --- Configuration summary ---------------------------------------------------------------------
st.markdown("---")
ui.section_label("Algorithm configuration")
cfg = pd.DataFrame(
    [
        ("Hybrid weights", str(config.HYBRID_WEIGHTS)),
        ("Top-N recommendations", config.TOP_N_RECOMMENDATIONS),
        ("Rule miner", config.HYBRID_RULE_MINER),
        ("Hybrid min support", config.HYBRID_ASSOCIATION_MIN_SUPPORT),
        ("Max antecedent size", config.HYBRID_MAX_ANTECEDENT_SIZE),
        ("Default min support (analysis)", config.DEFAULT_MIN_SUPPORT),
        ("Default min lift", config.DEFAULT_MIN_LIFT),
        ("CF min interactions", config.CF_MIN_INTERACTIONS),
        ("CF top neighbors", config.CF_TOP_SIMILAR_STUDENTS),
        ("Profile weights", str(config.PROFILE_WEIGHTS)),
        ("Evaluation K values", str(config.EVAL_K_VALUES)),
        ("Evaluation test fraction", config.EVAL_TEST_FRACTION),
    ],
    columns=["Setting", "Value"],
)
cfg["Value"] = cfg["Value"].astype(str)
st.dataframe(cfg, use_container_width=True, hide_index=True)

# --- Pipeline status ------------------------------------------------------------------------------
st.markdown("---")
ui.section_label("Pipeline status")
try:
    bundle = svc.engine_bundle()
    assoc = bundle["association"]
    st.markdown(
        f"""
- 🟢 **Engine bundle** — loaded ({len(bundle['histories'])} student histories, "
        f"{bundle['grade_matrix'].shape[0]}×{bundle['grade_matrix'].shape[1]} grade matrix)
- 🟢 **Association rules** — {len(assoc['rules']):,} rules mined once via "
        f"`{assoc['miner']}` (reused for all students)
- 🟢 **Similarity matrix** — {bundle['similarity_matrix'].shape[0]} students
- 🟢 **Evaluation CSVs** — "
        + ("present" if all(
            (config.PROJECT_ROOT / f).exists()
            for f in ("eval_metrics.csv", "eval_coverage.csv", "eval_runtimes.csv")
        ) else "missing — run evaluation/evaluate.py")
        """
    )
except Exception as exc:  # surface bundle failures loudly
    st.error(f"Engine bundle failed to build: {exc}")
