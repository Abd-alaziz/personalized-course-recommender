"""
Student profile / content-based course matching.

Phase 7. Scores how suitable each eligible course is for a student from
their declared profile — interests, major, academic level — plus two
history-based signals (past grades, engagement) when available. This is the
cold-start path: it produces recommendations even when collaborative
filtering has too little data to find neighbors.

Score (0-100, higher is better):

    score = 100 * sum(w_i * component_i)

Components (each in [0, 1], weights in config.PROFILE_WEIGHTS):

- interest_match (0.35): fraction of the student's interests whose
  INTEREST_CATEGORIES set (data_generation.catalog) contains the course
  category. Partial credit: 2 of 3 matching interests -> 0.67.
- major_match (0.20): 1.0 when the course category belongs to the major's
  MAJOR_CATEGORIES set, else 0.0. The major is the specialization signal
  available in the dataset.
- level_difficulty_fit (0.20): 1 - |difficulty_rank - expected_rank| / 2,
  where expected_rank comes from config.EXPECTED_DIFFICULTY_RANK (derived
  from the generator's ALLOWED_DIFFICULTY). A Year 1 student scores 1.0 on
  Beginner, 0.5 on Intermediate, 0.0 on Advanced.
- performance_fit (0.15): 1 - |readiness - difficulty_rank/3|, where
  readiness is the student's mean grade points / 4. Strong students fit
  harder courses; weak students fit easier ones. Neutral (0.5) with no
  finished grades.
- engagement_fit (0.10): mean engagement_score the student showed on past
  courses in the same category, / 100. Neutral (0.5) without activity.

Missing profile fields degrade to config.PROFILE_NEUTRAL_SCORE instead of
zero, so sparse profiles are not punished twice. Prerequisite enforcement
and attempted-course exclusion are hard filters applied before scoring
(preprocessing.eligible_courses_for_student) — they are not score
components.

Scores are normalized ranking scores, not probabilities of success.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import config
from data_generation.catalog import INTEREST_CATEGORIES, MAJOR_CATEGORIES
from preprocessing import preprocess
from utils.helpers import build_prerequisite_map, eligible_course_ids, split_multi_value

RECOMMENDATION_COLUMNS = [
    "course_id",
    "score",
    "rank",
    "interest_match",
    "major_match",
    "level_difficulty_fit",
    "performance_fit",
    "engagement_fit",
]

COMPONENT_COLUMNS = [
    "interest_match",
    "major_match",
    "level_difficulty_fit",
    "performance_fit",
    "engagement_fit",
]

NEUTRAL = config.PROFILE_NEUTRAL_SCORE


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_weights() -> None:
    total = sum(config.PROFILE_WEIGHTS.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"PROFILE_WEIGHTS must sum to 1.0, got {total}")
    missing = [c for c in COMPONENT_COLUMNS if c not in config.PROFILE_WEIGHTS]
    if missing:
        raise ValueError(f"PROFILE_WEIGHTS missing components: {missing}")


def _empty_recommendations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "course_id": pd.Series(dtype=object),
            "score": pd.Series(dtype=float),
            "rank": pd.Series(dtype=int),
            **{c: pd.Series(dtype=float) for c in COMPONENT_COLUMNS},
        }
    )[RECOMMENDATION_COLUMNS]


# ---------------------------------------------------------------------------
# Student context (computed once per student)
# ---------------------------------------------------------------------------


def build_student_context(
    student: pd.Series,
    enrollments: pd.DataFrame,
) -> dict[str, Any]:
    """Precompute the profile signals shared by all candidate courses.

    Returns a dict with interests, major, academic_level, and readiness
    (mean grade points / 4, or None when the student has no finished
    grades). Engagement affinity is computed separately by
    _category_engagement_means because it needs the courses table.
    """
    interests = split_multi_value(student.get("interests", ""))
    major = str(student.get("major", "") or "")
    level = str(student.get("academic_level", "") or "")

    # Readiness: mean grade points over finished attempts, scaled to [0, 1].
    sub = enrollments[enrollments["student_id"] == student["student_id"]]
    finished = sub[pd.to_numeric(sub["completed"], errors="coerce") == 1]
    points = finished["grade"].map(config.CF_GRADE_SCALE).dropna()
    readiness = float(points.mean() / 4.0) if len(points) else None

    return {
        "student_id": student["student_id"],
        "interests": interests,
        "major": major,
        "academic_level": level,
        "readiness": readiness,
    }


# ---------------------------------------------------------------------------
# Component scores (each returns a value in [0, 1])
# ---------------------------------------------------------------------------


def _interest_match(course_category: str, interests: list[str]) -> float:
    if not interests:
        return NEUTRAL
    hits = sum(
        1
        for interest in interests
        if course_category in INTEREST_CATEGORIES.get(interest, frozenset())
    )
    return hits / len(interests)


def _major_match(course_category: str, major: str) -> float:
    if not major:
        return NEUTRAL
    return 1.0 if course_category in MAJOR_CATEGORIES.get(major, frozenset()) else 0.0


def _level_difficulty_fit(difficulty: str, academic_level: str) -> float:
    diff_rank = config.DIFFICULTY_RANK.get(difficulty)
    expected = config.EXPECTED_DIFFICULTY_RANK.get(academic_level)
    if diff_rank is None or expected is None:
        return NEUTRAL
    return float(max(0.0, 1.0 - abs(diff_rank - expected) / 2.0))


def _performance_fit(difficulty: str, readiness: float | None) -> float:
    diff_rank = config.DIFFICULTY_RANK.get(difficulty)
    if diff_rank is None:
        return NEUTRAL
    if readiness is None:
        return NEUTRAL
    return float(max(0.0, 1.0 - abs(readiness - diff_rank / 3.0)))


def _engagement_fit(
    course_category: str, category_engagement: dict[str, float]
) -> float:
    if course_category not in category_engagement:
        return NEUTRAL
    return float(np.clip(category_engagement[course_category], 0.0, 1.0))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_courses_for_student(
    student_context: dict[str, Any],
    candidate_courses: pd.DataFrame,
    category_engagement: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Score candidate courses for one student with a full breakdown.

    `candidate_courses` must already be filtered (eligible + not attempted).
    Returns RECOMMENDATION_COLUMNS sorted by score desc, course_id asc.
    """
    _validate_weights()
    if candidate_courses.empty:
        return _empty_recommendations()

    category_engagement = category_engagement or {}
    rows = []
    for course in candidate_courses.itertuples(index=False):
        components = {
            "interest_match": _interest_match(course.category, student_context["interests"]),
            "major_match": _major_match(course.category, student_context["major"]),
            "level_difficulty_fit": _level_difficulty_fit(
                course.difficulty, student_context["academic_level"]
            ),
            "performance_fit": _performance_fit(
                course.difficulty, student_context["readiness"]
            ),
            "engagement_fit": _engagement_fit(course.category, category_engagement),
        }
        score = 100.0 * sum(
            config.PROFILE_WEIGHTS[name] * components[name]
            for name in COMPONENT_COLUMNS
        )
        rows.append({"course_id": course.course_id, "score": score, **components})

    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["score", "course_id"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    return result[RECOMMENDATION_COLUMNS]


def _category_engagement_means(
    activity: pd.DataFrame | None, courses: pd.DataFrame, student_id: str
) -> dict[str, float]:
    """Mean engagement_score per course category for one student."""
    if activity is None or activity.empty:
        return {}
    act = activity[activity["student_id"] == student_id]
    if act.empty:
        return {}
    category_lookup = dict(zip(courses["course_id"], courses["category"]))
    act = act.assign(category=act["course_id"].map(category_lookup))
    means = act.groupby("category")["engagement_score"].mean() / 100.0
    return {category: float(value) for category, value in means.items()}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def recommend_courses_for_student(
    student_id: str,
    students: pd.DataFrame,
    courses: pd.DataFrame,
    enrollments: pd.DataFrame,
    activity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Profile-match recommendations for one student.

    Candidates = eligible courses (prerequisites met by PASSED courses)
    minus every attempted course. Works with zero history: interest, major,
    and level signals still produce scores.
    """
    if student_id not in set(students["student_id"]):
        raise ValueError(f"Unknown student_id: {student_id!r}")
    student = students.loc[students["student_id"] == student_id].iloc[0]

    candidates = preprocess.eligible_courses_for_student(
        courses, enrollments, student_id, exclude_attempted=True
    )
    if candidates.empty:
        return _empty_recommendations()

    context = build_student_context(student, enrollments)
    engagement = _category_engagement_means(activity, courses, student_id)
    return score_courses_for_student(context, candidates, engagement)


def run_profile_matching(
    frames: dict[str, pd.DataFrame],
    student_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Batch profile matching for one or all students.

    Returns {"recommendations": long DataFrame} with columns
    student_id + RECOMMENDATION_COLUMNS.
    """
    preprocess._validate_frames(frames)
    students = frames["students"]
    courses = frames["courses"]
    enrollments = frames["enrollments"]
    activity = frames["activity"]

    if student_ids is None:
        student_ids = list(students["student_id"])
    else:
        unknown = [sid for sid in student_ids if sid not in set(students["student_id"])]
        if unknown:
            raise ValueError(f"Unknown student_ids: {unknown}")

    histories = preprocess.build_course_histories(enrollments)
    prerequisite_map = build_prerequisite_map(courses)
    rows: list[pd.DataFrame] = []
    for student_id in student_ids:
        student = students.loc[students["student_id"] == student_id].iloc[0]
        history = histories.get(student_id, {"attempted": set(), "passed": set()})
        eligible_ids = eligible_course_ids(courses, prerequisite_map, history["passed"])
        candidates = courses.loc[
            courses["course_id"].isin(eligible_ids)
            & ~courses["course_id"].isin(history["attempted"])
        ]
        if candidates.empty:
            continue
        context = build_student_context(student, enrollments)
        engagement = _category_engagement_means(activity, courses, student_id)
        recs = score_courses_for_student(context, candidates, engagement)
        recs.insert(0, "student_id", student_id)
        rows.append(recs)

    recommendations = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["student_id", *RECOMMENDATION_COLUMNS])
    )
    return {"recommendations": recommendations}
