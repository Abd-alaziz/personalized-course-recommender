"""
Service layer between the Streamlit UI and the recommendation pipeline.

Pages must call these functions instead of importing preprocessing or
mining code directly. Everything expensive is cached:

- load_frames(): the four generated CSVs (read once).
- engine_bundle(): preprocessed matrices + mined association rules —
  built ONCE per session via @st.cache_resource.
- Per-student recommendation calls are @st.cache_data keyed by
  student_id, so switching students never returns stale results and
  repeated selections are instant.

Outside a Streamlit runtime the st.cache_* decorators still work
(functions simply execute normally), so these are unit-testable.
"""

from typing import Any

import pandas as pd
import streamlit as st

import config
from algorithms import (
    collaborative_filtering,
    hybrid_recommender,
    profile_matching,
)
from data_generation.generate_dataset import load_generated_dataset
from preprocessing import preprocess
from utils import helpers


def refresh_all_caches() -> None:
    """Drop every cached function result.

    Call after the dataset changes on disk (e.g. a new student was added)
    so frames, matrices, mined rules, and per-student recommendations are
    rebuilt from the updated CSVs. Evaluation CSV caches are untouched —
    they describe a frozen Phase 9 run.
    """
    from services import learning_path_service

    for fn in (
        load_frames,
        student_ids,
        engine_bundle,
        course_transactions,
        hybrid_recommendations,
        profile_recommendations,
        cf_recommendations,
        mine_analysis,
        profile_preview_recommendations,
        learning_path_service.generate_learning_path,
    ):
        fn.clear()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_frames() -> dict[str, pd.DataFrame]:
    """The four generated dataset frames (students, courses,
    enrollments, learning_activity)."""
    if not helpers.data_files_exist():
        raise FileNotFoundError(
            "Dataset CSVs are missing from data/. Regenerate them with "
            "`python -m data_generation.generate_dataset`."
        )
    return load_generated_dataset()


@st.cache_data(show_spinner=False)
def student_ids() -> list[str]:
    return list(load_frames()["students"]["student_id"])


def is_valid_student(student_id: str) -> bool:
    return student_id in set(student_ids())


def student_label(student_id: str) -> str:
    """'S001 — Jane Doe' style label for selectors."""
    students = load_frames()["students"]
    row = students.loc[students["student_id"] == student_id]
    if row.empty:
        return student_id
    name = row.iloc[0]["name"]
    return f"{student_id} — {name}"


def student_options() -> list[str]:
    """Labels for st.selectbox; map back via student_id_from_label."""
    return [student_label(sid) for sid in student_ids()]


def student_id_from_label(label: str) -> str:
    return label.split(" ", 1)[0].strip()


# ---------------------------------------------------------------------------
# Cached engine bundle — built once per session
# ---------------------------------------------------------------------------


@st.cache_resource(
    show_spinner="Preparing recommendation engine (one-time mining)…"
)
def engine_bundle() -> dict[str, Any]:
    """Everything shared across students, computed exactly once.

    Contains the mined association-rule index plus the grade/similarity
    matrices and course histories the algorithms need. Rebuilt only when
    the Streamlit cache is cleared — dataset edits are not expected at
    runtime (the generator owns the CSVs).
    """
    frames = load_frames()
    students = frames["students"]

    association = hybrid_recommender.mine_rules_once(frames)

    # Reindex to ALL students so cold-start students (zero enrollments)
    # are present as zero vectors — same convention as the hybrid engine.
    grade_matrix = preprocess.build_grade_matrix(
        frames["enrollments"], frames["courses"]
    ).reindex(index=list(students["student_id"]))
    similarity_matrix = collaborative_filtering.calculate_student_similarity(
        grade_matrix
    )
    histories = preprocess.build_course_histories(frames["enrollments"])
    prerequisite_map = helpers.build_prerequisite_map(frames["courses"])

    return {
        "frames": frames,
        "association": association,
        "grade_matrix": grade_matrix,
        "similarity_matrix": similarity_matrix,
        "histories": histories,
        "prerequisite_map": prerequisite_map,
    }


@st.cache_data(show_spinner=False)
def course_transactions() -> pd.DataFrame:
    """Passed-course baskets used by the Data Mining page."""
    frames = load_frames()
    return preprocess.build_course_transactions(
        frames["enrollments"], frames["courses"]
    )


# ---------------------------------------------------------------------------
# Per-student recommendations (cached by student_id)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Generating hybrid recommendations…")
def hybrid_recommendations(student_id: str) -> pd.DataFrame:
    """Full hybrid output for one student (empty frame if none legal)."""
    bundle = engine_bundle()
    return hybrid_recommender.recommend_for_student(
        student_id,
        bundle["frames"],
        association=bundle["association"],
        grade_matrix=bundle["grade_matrix"],
        similarity_matrix=bundle["similarity_matrix"],
    )


@st.cache_data(show_spinner=False)
def profile_recommendations(student_id: str) -> pd.DataFrame:
    """Profile-matching output incl. score-breakdown columns."""
    bundle = engine_bundle()
    frames = bundle["frames"]
    return profile_matching.recommend_courses_for_student(
        student_id,
        frames["students"],
        frames["courses"],
        frames["enrollments"],
        frames["activity"],
    )


@st.cache_data(show_spinner=False)
def cf_recommendations(student_id: str) -> pd.DataFrame:
    """Collaborative-filtering output for one student."""
    bundle = engine_bundle()
    frames = bundle["frames"]
    return collaborative_filtering.recommend_courses_for_student(
        student_id,
        bundle["grade_matrix"],
        bundle["similarity_matrix"],
        frames["courses"],
        frames["enrollments"],
    )


@st.cache_data(
    show_spinner="Mining frequent itemsets and rules…",
)
def mine_analysis(min_support: float, miner: str) -> dict[str, Any]:
    """Run Apriori or FP-Growth on the full transaction set.

    Cached per (min_support, miner) — the Data Mining page can switch
    parameters without re-mining identical configurations. Returns the
    algorithm result plus wall-clock seconds for runtime comparison.
    """
    import time

    from algorithms import apriori, fp_growth

    transactions = course_transactions()
    runner = {"apriori": apriori.run_apriori, "fp_growth": fp_growth.run_fp_growth}[
        miner
    ]
    start = time.perf_counter()
    result = runner(transactions, min_support=min_support)
    elapsed = time.perf_counter() - start
    result["runtime_seconds"] = elapsed
    result["miner"] = miner
    result["min_support"] = min_support
    return result


# ---------------------------------------------------------------------------
# Student context for Dashboard / Profile pages
# ---------------------------------------------------------------------------


def _student_row(student_id: str) -> pd.Series:
    students = load_frames()["students"]
    row = students.loc[students["student_id"] == student_id]
    if row.empty:
        raise ValueError(f"Unknown student_id: {student_id!r}")
    return row.iloc[0]


def student_summary(student_id: str) -> dict[str, Any]:
    """Dashboard-ready snapshot of one student."""
    bundle = engine_bundle()
    row = _student_row(student_id)
    history = bundle["histories"].get(student_id, {})
    enrollments = bundle["frames"]["enrollments"]
    activity = bundle["frames"]["activity"]

    finished = enrollments[
        (enrollments["student_id"] == student_id)
        & (enrollments["completed"] == 1)
    ]
    in_progress = enrollments[
        (enrollments["student_id"] == student_id)
        & (enrollments["completed"] == 0)
    ]
    act = activity[activity["student_id"] == student_id]

    recs = hybrid_recommendations(student_id)
    return {
        "student_id": student_id,
        "name": row["name"],
        "major": row["major"],
        "academic_level": row["academic_level"],
        "interests": helpers.split_multi_value(row["interests"]),
        "n_passed": len(history.get("passed", set())),
        "n_finished": len(history.get("finished", set())),
        "n_attempted": len(history.get("attempted", set())),
        "n_in_progress": len(in_progress),
        "avg_grade": (
            float(finished["grade"].map(config.CF_GRADE_SCALE).mean())
            if not finished.empty
            else None
        ),
        "avg_engagement": (
            float(act["engagement_score"].mean()) if not act.empty else None
        ),
        "n_recommendations": len(recs),
        "top_recommendation": (
            recs.iloc[0]["course_id"] if not recs.empty else None
        ),
    }


def academic_progress(
    student_id: str,
    enrollments: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Calculable progress metrics for one student.

    Only uses fields that exist in enrollments.csv — no invented degree
    requirements or credit totals:

    - attempted   : enrollment rows (any status)
    - finished    : completed == 1 (final grade assigned, incl. F)
    - passed      : finished with a passing grade (A–D)
    - failed      : finished with F
    - in_progress : completed == 0
    - completion_rate : finished / attempted   ("transcript completion")
    - pass_rate       : passed / finished      ("grade pass rate")
    - avg_grade_points: mean CF_GRADE_SCALE over finished grades (None if none)
    """
    if enrollments is None:
        enrollments = load_frames()["enrollments"]
    sub = enrollments[enrollments["student_id"] == student_id]
    finished = sub[sub["completed"] == 1]
    passed_mask = finished["grade"].isin(config.PASSING_GRADES)
    n_attempted = len(sub)
    n_finished = len(finished)
    n_passed = int(passed_mask.sum())
    grade_points = finished["grade"].map(config.CF_GRADE_SCALE)
    return {
        "attempted": n_attempted,
        "finished": n_finished,
        "passed": n_passed,
        "failed": n_finished - n_passed,
        "in_progress": int((sub["completed"] == 0).sum()),
        "completion_rate": (n_finished / n_attempted) if n_attempted else 0.0,
        "pass_rate": (n_passed / n_finished) if n_finished else 0.0,
        "avg_grade_points": (
            float(grade_points.mean()) if n_finished else None
        ),
    }


def student_activity(
    student_id: str,
    activity: pd.DataFrame | None = None,
    courses: pd.DataFrame | None = None,
    enrollments: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Learning-activity rows for one student, enriched for display.

    learning_activity.csv has no timestamp, so recency comes from the
    matching enrollment's enrollment_date. Returns columns:
    enrollment_date, course_id, course_name, category, time_spent,
    lectures_watched, engagement_score — sorted most recent first.
    Empty DataFrame (with those columns) when no activity exists.
    """
    if activity is None or courses is None or enrollments is None:
        frames = load_frames()
        activity = activity if activity is not None else frames["activity"]
        courses = courses if courses is not None else frames["courses"]
        enrollments = (
            enrollments if enrollments is not None else frames["enrollments"]
        )

    columns = [
        "enrollment_date", "course_id", "course_name", "category",
        "time_spent", "lectures_watched", "engagement_score",
    ]
    act = activity[activity["student_id"] == student_id]
    if act.empty:
        return pd.DataFrame(columns=columns)

    meta = courses[["course_id", "course_name", "category"]]
    enr = enrollments[["student_id", "course_id", "enrollment_date"]]
    out = (
        act.merge(meta, on="course_id", how="left")
        .merge(enr, on=["student_id", "course_id"], how="left")
    )
    out["enrollment_date"] = pd.to_datetime(
        out["enrollment_date"], errors="coerce"
    )
    return out[columns].sort_values(
        ["enrollment_date", "course_id"], ascending=[False, True]
    ).reset_index(drop=True)


def transcript(student_id: str) -> pd.DataFrame:
    """Finished enrollments joined with course metadata + engagement."""
    bundle = engine_bundle()
    frames = bundle["frames"]
    finished = frames["enrollments"][
        (frames["enrollments"]["student_id"] == student_id)
        & (frames["enrollments"]["completed"] == 1)
    ].copy()
    if finished.empty:
        return finished
    finished = finished.merge(
        frames["courses"][["course_id", "course_name", "category", "difficulty"]],
        on="course_id",
        how="left",
    )
    finished["passed"] = finished["grade"].isin(config.PASSING_GRADES)
    eng = frames["activity"].groupby(["student_id", "course_id"])[
        "engagement_score"
    ].mean()
    finished["engagement_score"] = [
        eng.get((student_id, cid), float("nan"))
        for cid in finished["course_id"]
    ]
    return finished.sort_values("enrollment_date")


def current_enrollments(student_id: str) -> pd.DataFrame:
    """In-progress (completed == 0) enrollment rows."""
    bundle = engine_bundle()
    frames = bundle["frames"]
    rows = frames["enrollments"][
        (frames["enrollments"]["student_id"] == student_id)
        & (frames["enrollments"]["completed"] == 0)
    ].copy()
    if rows.empty:
        return rows
    return rows.merge(
        frames["courses"][["course_id", "course_name", "category", "difficulty"]],
        on="course_id",
        how="left",
    )


def course_details(course_ids: list[str]) -> pd.DataFrame:
    """Catalog rows (name, category, difficulty, description, prereqs)
    for the given course_ids, preserving input order."""
    courses = load_frames()["courses"].set_index("course_id")
    return courses.reindex(course_ids).reset_index()


def prerequisite_names(course_id: str) -> list[str]:
    """Human-readable prerequisite course names for one course."""
    courses = load_frames()["courses"].set_index("course_id")
    prereq_ids = helpers.split_multi_value(
        courses.loc[course_id, "prerequisites"]
        if course_id in courses.index
        else ""
    )
    names = []
    for pid in prereq_ids:
        if pid in courses.index:
            names.append(f"{pid} — {courses.loc[pid, 'course_name']}")
    return names


# ---------------------------------------------------------------------------
# Evaluation results (Phase 9 CSVs)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_eval_metrics() -> pd.DataFrame:
    return pd.read_csv(config.PROJECT_ROOT / "eval_metrics.csv")


@st.cache_data(show_spinner=False)
def load_eval_coverage() -> pd.DataFrame:
    return pd.read_csv(config.PROJECT_ROOT / "eval_coverage.csv")


@st.cache_data(show_spinner=False)
def load_eval_runtimes() -> pd.DataFrame:
    return pd.read_csv(config.PROJECT_ROOT / "eval_runtimes.csv")


# ---------------------------------------------------------------------------
# What-if profile preview (Student Profile page)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def profile_preview_recommendations(
    student_id: str,
    interests: tuple[str, ...],
    major: str,
) -> pd.DataFrame:
    """Profile-matching scores under a hypothetical profile.

    The generated dataset is never modified — a temporary copy of the
    students frame is passed to the algorithm.
    """
    bundle = engine_bundle()
    frames = bundle["frames"]
    students = frames["students"].copy()
    mask = students["student_id"] == student_id
    students.loc[mask, "interests"] = ";".join(interests)
    students.loc[mask, "major"] = major
    return profile_matching.recommend_courses_for_student(
        student_id,
        students,
        frames["courses"],
        frames["enrollments"],
        frames["activity"],
    )
