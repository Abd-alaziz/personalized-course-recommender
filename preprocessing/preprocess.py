"""
Phase 3: preprocessing — turn raw tables into mining-ready structures.

Inputs are the four frames produced by data_generation (or loaded from data/
via load_generated_dataset). Outputs feed algorithms/ (Apriori, FP-Growth,
collaborative filtering, profile matching), evaluation/, and services/.

Design notes
------------
- Market-basket transactions contain PASSED courses only (completed == 1 and
  grade in config.PASSING_GRADES). Failed (F) and in-progress attempts are not
  items: they are not evidence that a student "has" a course.
- The grade matrix stores grade points (config.CF_GRADE_SCALE) for finished
  attempts. Missing cells stay NaN so "never attempted" remains distinct from
  "attempted and failed" (F maps to 0.0).
- The engagement matrix stores learning_activity.engagement_score per attempt.
- Eligibility uses the same prerequisite rule as the generator: a course is
  eligible when every prerequisite is in the student's PASSED set.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config
from utils.helpers import build_prerequisite_map, eligible_course_ids

REQUIRED_TABLES = ("students", "courses", "enrollments", "activity")
ENROLLMENT_REQUIRED_COLUMNS = [
    "student_id",
    "course_id",
    "grade",
    "completed",
    "enrollment_date",
]
ACTIVITY_REQUIRED_COLUMNS = [
    "student_id",
    "course_id",
    "time_spent",
    "lectures_watched",
    "engagement_score",
]


# ---------------------------------------------------------------------------
# Validation and cleaning
# ---------------------------------------------------------------------------


def _validate_frames(frames: dict[str, pd.DataFrame]) -> None:
    missing_tables = [name for name in REQUIRED_TABLES if name not in frames]
    if missing_tables:
        raise ValueError(f"Missing dataset tables: {missing_tables}")
    for column in ENROLLMENT_REQUIRED_COLUMNS:
        if column not in frames["enrollments"].columns:
            raise ValueError(f"enrollments is missing column '{column}'")
    for column in ACTIVITY_REQUIRED_COLUMNS:
        if column not in frames["activity"].columns:
            raise ValueError(f"activity is missing column '{column}'")
    if "course_id" not in frames["courses"].columns:
        raise ValueError("courses is missing column 'course_id'")


def _clean_enrollments(enrollments: pd.DataFrame) -> pd.DataFrame:
    """Return enrollments with normalized dtypes and no keyless rows.

    - completed is coerced to int in {0, 1}; unparseable values become 0
      (treated as in progress, the safer default for mining).
    - grade is stripped; missing values become "".
    - Rows without a student_id or course_id are dropped.
    - Duplicate (student_id, course_id) attempts keep the first row.
    """
    df = enrollments.copy()
    df["completed"] = (
        pd.to_numeric(df["completed"], errors="coerce").fillna(0).astype(int).clip(0, 1)
    )
    df["grade"] = df["grade"].fillna("").astype(str).str.strip()
    df = df[df["student_id"].astype(str).str.strip().ne("")]
    df = df[df["course_id"].astype(str).str.strip().ne("")]
    return df.drop_duplicates(subset=["student_id", "course_id"], keep="first")


def _clean_activity(activity: pd.DataFrame) -> pd.DataFrame:
    df = activity.copy()
    df["engagement_score"] = pd.to_numeric(
        df["engagement_score"], errors="coerce"
    )
    return df.dropna(subset=["student_id", "course_id", "engagement_score"])


# ---------------------------------------------------------------------------
# Enrollment subsets
# ---------------------------------------------------------------------------


def is_finished(enrollments: pd.DataFrame) -> pd.Series:
    """Boolean mask: the attempt has a final grade (including F)."""
    return _clean_enrollments(enrollments)["completed"] == 1


def passed_enrollments(enrollments: pd.DataFrame) -> pd.DataFrame:
    """Finished attempts with a passing grade (A–D). These unlock prerequisites."""
    df = _clean_enrollments(enrollments)
    return df[(df["completed"] == 1) & (df["grade"].isin(config.PASSING_GRADES))]


def finished_enrollments(enrollments: pd.DataFrame) -> pd.DataFrame:
    """All finished attempts, including failures."""
    df = _clean_enrollments(enrollments)
    return df[df["completed"] == 1]


# ---------------------------------------------------------------------------
# Mining-ready matrices
# ---------------------------------------------------------------------------


def _student_index(enrollments: pd.DataFrame) -> pd.Index:
    return pd.Index(sorted(enrollments["student_id"].unique()), name="student_id")


def build_course_transactions(
    enrollments: pd.DataFrame, courses: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One-hot market-basket matrix for Apriori / FP-Growth.

    Rows are students, columns are course_ids, cells are True when the
    student PASSED that course. Suitable for mlxtend's apriori/fp_growth,
    which expect one boolean DataFrame per transaction.
    """
    df = _clean_enrollments(enrollments)
    students = _student_index(df)
    if courses is not None:
        columns = pd.Index(list(courses["course_id"]), name="course_id")
    else:
        columns = pd.Index(sorted(df["course_id"].unique()), name="course_id")

    passed = passed_enrollments(df)
    if passed.empty:
        return pd.DataFrame(False, index=students, columns=columns)

    baskets = pd.crosstab(passed["student_id"], passed["course_id"]).gt(0)
    return baskets.reindex(index=students, columns=columns, fill_value=False).astype(bool)


def build_grade_matrix(
    enrollments: pd.DataFrame, courses: pd.DataFrame | None = None
) -> pd.DataFrame:
    """student_id x course_id matrix of grade points (config.CF_GRADE_SCALE).

    Only finished attempts produce a value; every other cell is NaN.
    Suitable for user-based collaborative filtering after NaN handling.
    """
    df = _clean_enrollments(enrollments)
    finished = df[df["completed"] == 1].copy()
    finished["points"] = finished["grade"].map(config.CF_GRADE_SCALE)
    finished = finished.dropna(subset=["points"])

    if finished.empty:
        matrix = pd.DataFrame(index=_student_index(df))
    else:
        matrix = finished.pivot_table(
            index="student_id",
            columns="course_id",
            values="points",
            aggfunc="first",
        )
        matrix = matrix.reindex(index=_student_index(df))

    if courses is not None:
        matrix = matrix.reindex(columns=list(courses["course_id"]))
    return matrix.astype(float)


def build_engagement_matrix(
    activity: pd.DataFrame, courses: pd.DataFrame | None = None
) -> pd.DataFrame:
    """student_id x course_id matrix of engagement_score (0–100).

    One value per attempt, including in-progress courses. Missing pairs are NaN.
    """
    df = _clean_activity(activity)
    matrix = df.pivot_table(
        index="student_id",
        columns="course_id",
        values="engagement_score",
        aggfunc="first",
    )
    matrix = matrix.reindex(index=_student_index(df))
    if courses is not None:
        matrix = matrix.reindex(columns=list(courses["course_id"]))
    return matrix.astype(float)


# ---------------------------------------------------------------------------
# Per-student history and eligibility
# ---------------------------------------------------------------------------


def build_course_histories(
    enrollments: pd.DataFrame,
) -> dict[str, dict[str, set[str]]]:
    """student_course_history() for every student in one pass.

    Batch version for evaluation and the recommendation service, which
    would otherwise re-clean the full enrollments frame per student.
    """
    df = _clean_enrollments(enrollments)
    finished_mask = df["completed"] == 1
    passed_mask = finished_mask & df["grade"].isin(config.PASSING_GRADES)

    histories: dict[str, dict[str, set[str]]] = {}
    for student_id, sub in df.groupby("student_id"):
        idx = sub.index
        histories[student_id] = {
            "attempted": set(sub["course_id"]),
            "finished": set(sub.loc[finished_mask.loc[idx], "course_id"]),
            "passed": set(sub.loc[passed_mask.loc[idx], "course_id"]),
        }
    return histories


def student_course_history(
    enrollments: pd.DataFrame, student_id: str
) -> dict[str, set[str]]:
    """Course sets for one student.

    - attempted: every course_id with an enrollment row (pass, fail, or
      in progress) — these must never be recommended again.
    - finished: completed attempts with any final grade.
    - passed: completed attempts with a passing grade — the set that unlocks
      prerequisites and defines market-basket items.
    """
    df = _clean_enrollments(enrollments)
    sub = df[df["student_id"] == student_id]
    finished_mask = sub["completed"] == 1
    passed_mask = finished_mask & sub["grade"].isin(config.PASSING_GRADES)
    return {
        "attempted": set(sub["course_id"]),
        "finished": set(sub.loc[finished_mask, "course_id"]),
        "passed": set(sub.loc[passed_mask, "course_id"]),
    }


def eligible_courses_for_student(
    courses: pd.DataFrame,
    enrollments: pd.DataFrame,
    student_id: str,
    exclude_attempted: bool = True,
) -> pd.DataFrame:
    """Courses a student may still take: prerequisites met and not attempted.

    Prerequisites are checked against the student's PASSED set. With
    `exclude_attempted` (default), courses the student already tried —
    passed, failed, or in progress — are removed, which is the candidate
    pool for recommendation.
    """
    prerequisite_map = build_prerequisite_map(courses)
    history = student_course_history(enrollments, student_id)
    course_ids = eligible_course_ids(courses, prerequisite_map, history["passed"])
    eligible = courses.loc[courses["course_id"].isin(course_ids)]
    if exclude_attempted:
        eligible = eligible.loc[~eligible["course_id"].isin(history["attempted"])]
    return eligible.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Convenience bundle
# ---------------------------------------------------------------------------


def build_mining_inputs(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build every mining-ready artifact in one call.

    Returns a dict with:
    - transactions: one-hot basket matrix for Apriori / FP-Growth
    - grade_matrix: grade-point matrix for collaborative filtering
    - engagement_matrix: engagement matrix for CF/profile signals
    - prerequisite_map: course_id -> frozenset of prerequisite ids
    """
    _validate_frames(frames)
    courses = frames["courses"]
    enrollments = frames["enrollments"]
    activity = frames["activity"]
    return {
        "transactions": build_course_transactions(enrollments, courses),
        "grade_matrix": build_grade_matrix(enrollments, courses),
        "engagement_matrix": build_engagement_matrix(activity, courses),
        "prerequisite_map": build_prerequisite_map(courses),
    }
