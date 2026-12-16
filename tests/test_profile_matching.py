"""Phase 7 checks: profile matching scores, breakdown, and cold start.

Hand-computed fixture:

    students:
      ST1  Data Science major, Year 3, interests "Data Science;Mathematics",
           passed C01(A), C02(B) -> readiness 0.875
      ST2  Cyber Security major, Year 1, interests "Cyber Security",
           passed C01(A), C02 in progress -> readiness 1.0
      ST3  Information Systems, Year 2, interests "Business Analytics",
           NO enrollments (cold start)
      ST4  empty major/interests, Year 2, no enrollments (missing profile)

    courses: C01 Intro/Programming/Beg, C02 Python<-C01,
             C03 Stats/Mathematics/Beg<-C01, C04 ML/AI/Adv<-C02+C03,
             C05 Marketing/Business/Beg, C06 Cyber/Cyber Security/Int<-C01

    activity: ST1 Programming mean engagement 85, ST2 Programming 95.

ST1 candidates {C03, C05, C06}; expected scores:
  C03 = 100*(.35*1.0 + .20*1.0 + .20*0.5 + .15*0.4583 + .10*0.5) = 76.875
  C06 = 100*(.35*0   + .20*0   + .20*1.0 + .15*0.7917 + .10*0.5) = 36.875
  C05 = 100*(.35*0   + .20*0   + .20*0.5 + .15*0.4583 + .10*0.5) = 21.875

ST2 candidates {C03, C05, C06} (C02 attempted in-progress -> excluded):
  C06 = 100*(.35*1.0 + .20*1.0 + .20*0.5 + .15*0.6667 + .10*0.5) = 80.0
  C03 = C05 = 100*(0 + 0 + .20*1.0 + .15*0.3333 + .10*0.5) = 30.0 (tie -> C03 first)

ST3 cold start candidates {C01, C05} (only no-prerequisite courses):
  C05 = 100*(.35*1.0 + .20*1.0 + .20*0.75 + .15*0.5 + .10*0.5) = 82.5
  C01 = 100*(0 + 0 + .20*0.75 + .15*0.5 + .10*0.5) = 27.5
"""

import numpy as np
import pandas as pd
import pytest

import config
from algorithms import profile_matching as pm
from preprocessing import preprocess
from utils.helpers import build_prerequisite_map

SEP = config.MULTI_VALUE_SEPARATOR


@pytest.fixture
def students() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["ST1", "Alice", "Data Science", "Year 3", "Data Science;Mathematics"],
            ["ST2", "Bob", "Cyber Security", "Year 1", "Cyber Security"],
            ["ST3", "Carol", "Information Systems", "Year 2", "Business Analytics"],
            ["ST4", "Dan", "", "Year 2", ""],
        ],
        columns=["student_id", "name", "major", "academic_level", "interests"],
    )


@pytest.fixture
def courses() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["C01", "Intro", "Programming", "Beginner", "", "x"],
            ["C02", "Python", "Programming", "Beginner", "C01", "x"],
            ["C03", "Stats", "Mathematics", "Beginner", "C01", "x"],
            ["C04", "ML", "Artificial Intelligence", "Advanced", f"C02{SEP}C03", "x"],
            ["C05", "Marketing", "Business", "Beginner", "", "x"],
            ["C06", "Cyber", "Cyber Security", "Intermediate", "C01", "x"],
        ],
        columns=[
            "course_id",
            "course_name",
            "category",
            "difficulty",
            "prerequisites",
            "skills",
        ],
    )


@pytest.fixture
def enrollments() -> pd.DataFrame:
    rows = [
        ["ST1", "C01", "A", 1],
        ["ST1", "C02", "B", 1],
        ["ST2", "C01", "A", 1],
        ["ST2", "C02", "", 0],  # in progress -> attempted, not passed
    ]
    return pd.DataFrame(
        rows, columns=["student_id", "course_id", "grade", "completed"]
    ).assign(enrollment_date="2025-09-01")


@pytest.fixture
def activity() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["ST1", "C01", 10.0, 5, 90.0],
            ["ST1", "C02", 20.0, 8, 80.0],
            ["ST2", "C01", 12.0, 5, 95.0],
        ],
        columns=[
            "student_id",
            "course_id",
            "time_spent",
            "lectures_watched",
            "engagement_score",
        ],
    )


def _recommend(sid, students, courses, enrollments, activity):
    return pm.recommend_courses_for_student(
        sid, students, courses, enrollments, activity
    )


# ---------------------------------------------------------------------------
# Hand-verified scores
# ---------------------------------------------------------------------------


def test_st1_scores_match_hand_calculation(students, courses, enrollments, activity):
    recs = _recommend("ST1", students, courses, enrollments, activity)
    assert list(recs.columns) == pm.RECOMMENDATION_COLUMNS
    assert recs["course_id"].tolist() == ["C03", "C06", "C05"]
    assert recs["rank"].tolist() == [1, 2, 3]

    by_id = recs.set_index("course_id")
    assert by_id.loc["C03", "score"] == pytest.approx(76.875)
    assert by_id.loc["C06", "score"] == pytest.approx(36.875)
    assert by_id.loc["C05", "score"] == pytest.approx(21.875)

    # Breakdown columns reflect the components used in the hand calculation.
    assert by_id.loc["C03", "interest_match"] == pytest.approx(1.0)
    assert by_id.loc["C03", "major_match"] == pytest.approx(1.0)
    assert by_id.loc["C03", "level_difficulty_fit"] == pytest.approx(0.5)
    assert by_id.loc["C03", "performance_fit"] == pytest.approx(0.4583, abs=1e-3)
    assert by_id.loc["C03", "engagement_fit"] == pytest.approx(0.5)


def test_st2_scores_match_hand_calculation(students, courses, enrollments, activity):
    recs = _recommend("ST2", students, courses, enrollments, activity)
    assert recs["course_id"].tolist() == ["C06", "C03", "C05"]
    by_id = recs.set_index("course_id")
    assert by_id.loc["C06", "score"] == pytest.approx(80.0)
    # C03 and C05 tie at 30.0; deterministic order puts C03 first.
    assert by_id.loc["C03", "score"] == pytest.approx(30.0)
    assert by_id.loc["C05", "score"] == pytest.approx(30.0)
    assert by_id.loc["C06", "interest_match"] == pytest.approx(1.0)
    assert by_id.loc["C06", "level_difficulty_fit"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Cold start and missing profile
# ---------------------------------------------------------------------------


def test_cold_start_student_still_gets_recommendations(
    students, courses, enrollments, activity
):
    recs = _recommend("ST3", students, courses, enrollments, activity)
    assert recs["course_id"].tolist() == ["C05", "C01"]
    by_id = recs.set_index("course_id")
    assert by_id.loc["C05", "score"] == pytest.approx(82.5)
    assert by_id.loc["C01", "score"] == pytest.approx(27.5)
    # History-based components are neutral for a student with no grades.
    assert by_id.loc["C05", "performance_fit"] == pytest.approx(0.5)
    assert by_id.loc["C05", "engagement_fit"] == pytest.approx(0.5)


def test_missing_profile_fields_use_neutral_components(
    students, courses, enrollments, activity
):
    recs = _recommend("ST4", students, courses, enrollments, activity)
    assert len(recs) == 2  # C01 and C05, the only prerequisite-free courses
    # Every component neutral-ish except level fit -> identical scores.
    assert recs["score"].nunique() == 1
    assert recs["score"].iloc[0] == pytest.approx(55.0)
    for column in ("interest_match", "major_match"):
        assert np.allclose(recs[column], 0.5)


# ---------------------------------------------------------------------------
# Filtering rules
# ---------------------------------------------------------------------------


def test_attempted_and_in_progress_courses_excluded(
    students, courses, enrollments, activity
):
    recs = _recommend("ST1", students, courses, enrollments, activity)
    assert not {"C01", "C02"} & set(recs["course_id"])
    # ST2's in-progress C02 must not be recommended either.
    recs2 = _recommend("ST2", students, courses, enrollments, activity)
    assert "C02" not in set(recs2["course_id"])


def test_prerequisites_enforced(students, courses, enrollments, activity):
    recs = _recommend("ST1", students, courses, enrollments, activity)
    # C04 needs C02 AND C03; ST1 passed C02 but not C03.
    assert "C04" not in set(recs["course_id"])


def test_unknown_student_raises(students, courses, enrollments, activity):
    with pytest.raises(ValueError):
        _recommend("ST999", students, courses, enrollments, activity)


def test_deterministic_output(students, courses, enrollments, activity):
    first = _recommend("ST1", students, courses, enrollments, activity)
    second = _recommend("ST1", students, courses, enrollments, activity)
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Component unit checks
# ---------------------------------------------------------------------------


def test_interest_match_partial_credit():
    # ST1 interests {Data Science, Mathematics}: "Databases" is in the Data
    # Science set but not the Mathematics set -> 1/2.
    context = {
        "interests": ["Data Science", "Mathematics"],
        "major": "Data Science",
        "academic_level": "Year 3",
        "readiness": None,
    }
    courses_df = pd.DataFrame(
        [["CX", "DB Course", "Databases", "Beginner", "", "x"]],
        columns=["course_id", "course_name", "category", "difficulty", "prerequisites", "skills"],
    )
    recs = pm.score_courses_for_student(context, courses_df)
    assert recs.loc[0, "interest_match"] == pytest.approx(0.5)


def test_level_difficulty_fit_boundaries():
    context = {
        "interests": [],
        "major": "",
        "academic_level": "Year 1",
        "readiness": None,
    }
    courses_df = pd.DataFrame(
        [
            ["B", "b", "X", "Beginner", "", "x"],
            ["I", "i", "X", "Intermediate", "", "x"],
            ["A", "a", "X", "Advanced", "", "x"],
        ],
        columns=["course_id", "course_name", "category", "difficulty", "prerequisites", "skills"],
    )
    recs = pm.score_courses_for_student(context, courses_df).set_index("course_id")
    assert recs.loc["B", "level_difficulty_fit"] == pytest.approx(1.0)
    assert recs.loc["I", "level_difficulty_fit"] == pytest.approx(0.5)
    assert recs.loc["A", "level_difficulty_fit"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Batch pipeline + real dataset
# ---------------------------------------------------------------------------


def test_run_profile_matching_batch(students, courses, enrollments, activity):
    frames = {
        "students": students,
        "courses": courses,
        "enrollments": enrollments,
        "activity": activity,
    }
    result = pm.run_profile_matching(frames)
    recs = result["recommendations"]
    assert list(recs.columns) == ["student_id", *pm.RECOMMENDATION_COLUMNS]
    assert set(recs["student_id"]) == {"ST1", "ST2", "ST3", "ST4"}

    with pytest.raises(ValueError):
        pm.run_profile_matching(frames, student_ids=["ST999"])


def test_profile_matching_on_generated_dataset(dataset):
    result = pm.run_profile_matching(dataset)
    recs = result["recommendations"]
    assert not recs.empty
    assert list(recs.columns) == ["student_id", *pm.RECOMMENDATION_COLUMNS]
    assert recs["score"].between(0, 100).all()

    prereq_map = build_prerequisite_map(dataset["courses"])
    histories = preprocess.build_course_histories(dataset["enrollments"])
    for row in recs.itertuples(index=False):
        history = histories[row.student_id]
        assert row.course_id not in history["attempted"]
        assert prereq_map[row.course_id] <= history["passed"]

    # Students get recommendations whenever a legal candidate exists —
    # including cold profiles, since interest/major/level need no history.
    # The only exceptions are students with zero eligible candidates
    # (e.g. failed prerequisites leave nothing legal to suggest).
    students_with_candidates = {
        sid
        for sid in dataset["students"]["student_id"]
        if not preprocess.eligible_courses_for_student(
            dataset["courses"], dataset["enrollments"], sid
        ).empty
    }
    assert set(recs["student_id"]) == students_with_candidates
    assert len(students_with_candidates) >= 0.95 * len(dataset["students"])
