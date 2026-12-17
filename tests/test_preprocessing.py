"""Phase 3 checks: preprocessing matrices, eligibility, and cleaning."""

import numpy as np
import pandas as pd
import pytest

import config
from preprocessing import preprocess
from utils.helpers import (
    build_prerequisite_map,
    eligible_course_ids,
    min_max_normalize,
    split_multi_value,
    unmet_prerequisites,
)

SEP = config.MULTI_VALUE_SEPARATOR


@pytest.fixture
def tiny_courses() -> pd.DataFrame:
    """C01 -> C02 -> C03 chain plus an independent course C04."""
    return pd.DataFrame(
        [
            ["C01", "Intro", "Programming", "Beginner", "", "a;b"],
            ["C02", "Python", "Programming", "Beginner", "C01", "python"],
            ["C03", "ML", "AI", "Advanced", f"C02{SEP}C01", "ml"],
            ["C04", "Marketing", "Business", "Beginner", "", "ads"],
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
def tiny_enrollments() -> pd.DataFrame:
    """Three students covering pass / fail / in-progress cases.

    S001: passed C01, C02; failed C03 is impossible (prereq) so uses C04 fail.
    S002: passed C01 only -> C02 eligible, C03 not.
    S003: in-progress C01 -> nothing passed, C02 not eligible.
    """
    return pd.DataFrame(
        [
            # student, course, grade, completed, date
            ["S001", "C01", "A", 1, "2025-09-01"],
            ["S001", "C02", "B", 1, "2025-10-01"],
            ["S001", "C04", "F", 1, "2025-11-01"],
            ["S002", "C01", "C", 1, "2025-09-01"],
            ["S003", "C01", "", 0, "2026-01-01"],
        ],
        columns=[
            "student_id",
            "course_id",
            "grade",
            "completed",
            "enrollment_date",
        ],
    )


@pytest.fixture
def tiny_activity() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["S001", "C01", 10.0, 5, 90.0],
            ["S001", "C02", 20.0, 8, 80.0],
            ["S001", "C04", 15.0, 6, 40.0],
            ["S002", "C01", 12.0, 5, 70.0],
            ["S003", "C01", 5.0, 2, 30.0],
        ],
        columns=[
            "student_id",
            "course_id",
            "time_spent",
            "lectures_watched",
            "engagement_score",
        ],
    )


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def test_split_multi_value():
    assert split_multi_value("") == []
    assert split_multi_value(None) == []
    assert split_multi_value("a;b;; c ") == ["a", "b", "c"]


def test_min_max_normalize():
    series = pd.Series([1.0, 3.0, 5.0])
    normalized = min_max_normalize(series)
    assert normalized.tolist() == pytest.approx([0.0, 0.5, 1.0])
    # Constant input must not divide by zero.
    assert min_max_normalize(pd.Series([2.0, 2.0])).eq(0.0).all()


def test_prerequisite_helpers(tiny_courses):
    prereq_map = build_prerequisite_map(tiny_courses)
    assert prereq_map["C03"] == frozenset({"C01", "C02"})
    assert prereq_map["C01"] == frozenset()

    assert unmet_prerequisites("C03", prereq_map, {"C01"}) == frozenset({"C02"})
    assert eligible_course_ids(tiny_courses, prereq_map, {"C01"}) == [
        "C01",
        "C02",
        "C04",
    ]
    assert eligible_course_ids(tiny_courses, prereq_map, {"C01", "C02"}) == [
        "C01",
        "C02",
        "C03",
        "C04",
    ]


# ---------------------------------------------------------------------------
# Transactions (Apriori / FP-Growth input)
# ---------------------------------------------------------------------------


def test_transactions_contain_only_passed_courses(
    tiny_enrollments, tiny_courses
):
    transactions = preprocess.build_course_transactions(
        tiny_enrollments, tiny_courses
    )

    assert list(transactions.columns) == ["C01", "C02", "C03", "C04"]
    assert list(transactions.index) == ["S001", "S002", "S003"]
    assert transactions.dtypes.eq(bool).all()

    # S001 passed C01 and C02; the F on C04 must NOT appear.
    assert transactions.loc["S001"].tolist() == [True, True, False, False]
    # S002 passed only C01.
    assert transactions.loc["S002"].tolist() == [True, False, False, False]
    # S003's C01 is in progress -> empty basket.
    assert not transactions.loc["S003"].any()


def test_transactions_without_courses_uses_observed_ids(tiny_enrollments):
    transactions = preprocess.build_course_transactions(tiny_enrollments)
    assert set(transactions.columns) == {"C01", "C02", "C04"}


# ---------------------------------------------------------------------------
# Grade and engagement matrices (CF / profile input)
# ---------------------------------------------------------------------------


def test_grade_matrix_values_and_missingness(
    tiny_enrollments, tiny_courses
):
    matrix = preprocess.build_grade_matrix(tiny_enrollments, tiny_courses)

    assert list(matrix.index) == ["S001", "S002", "S003"]
    assert list(matrix.columns) == ["C01", "C02", "C03", "C04"]

    # Grade points come from config.CF_GRADE_SCALE: A=4, B=3, C=2, F=0.
    assert matrix.loc["S001", "C01"] == 4.0
    assert matrix.loc["S001", "C02"] == 3.0
    assert matrix.loc["S001", "C04"] == 0.0  # failed attempt is a real 0
    # In-progress C01 for S003 and never-attempted cells stay NaN.
    assert np.isnan(matrix.loc["S003", "C01"])
    assert np.isnan(matrix.loc["S002", "C02"])


def test_engagement_matrix(tiny_activity, tiny_courses):
    matrix = preprocess.build_engagement_matrix(tiny_activity, tiny_courses)
    assert matrix.loc["S001", "C01"] == 90.0
    assert matrix.loc["S003", "C01"] == 30.0  # in-progress attempts count here
    assert np.isnan(matrix.loc["S002", "C04"])


# ---------------------------------------------------------------------------
# History and eligibility
# ---------------------------------------------------------------------------


def test_student_course_history(tiny_enrollments):
    history = preprocess.student_course_history(tiny_enrollments, "S001")
    assert history["attempted"] == {"C01", "C02", "C04"}
    assert history["finished"] == {"C01", "C02", "C04"}
    assert history["passed"] == {"C01", "C02"}  # F on C04 excluded


def test_eligible_courses_for_student(tiny_enrollments, tiny_courses):
    eligible = preprocess.eligible_courses_for_student(
        tiny_courses, tiny_enrollments, "S002"
    )
    # S002 passed C01: C02's prerequisite is met, C03 still needs C02,
    # and attempted C01 is excluded from recommendations.
    assert eligible["course_id"].tolist() == ["C02", "C04"]


def test_eligible_courses_include_attempted_when_requested(
    tiny_enrollments, tiny_courses
):
    eligible = preprocess.eligible_courses_for_student(
        tiny_courses,
        tiny_enrollments,
        "S002",
        exclude_attempted=False,
    )
    assert "C01" in eligible["course_id"].tolist()


# ---------------------------------------------------------------------------
# Cleaning and validation
# ---------------------------------------------------------------------------


def test_cleaning_handles_missing_and_duplicate_rows(tiny_enrollments):
    messy = pd.concat(
        [
            tiny_enrollments,
            pd.DataFrame(
                [
                    ["S004", "", "A", 1],      # no course -> dropped
                    ["", "C01", "A", 1],       # no student -> dropped
                    ["S002", "C01", "A", 1],   # duplicate pair -> first kept (C)
                ],
                columns=["student_id", "course_id", "grade", "completed"],
            ),
        ],
        ignore_index=True,
    )
    history = preprocess.student_course_history(messy, "S002")
    assert history["passed"] == {"C01"}
    grade = preprocess.build_grade_matrix(messy)
    assert grade.loc["S002", "C01"] == 2.0  # first row's C grade, not the dup A


def test_build_mining_inputs_validates_frames(tiny_enrollments, tiny_courses, tiny_activity):
    with pytest.raises(ValueError):
        preprocess.build_mining_inputs({"students": pd.DataFrame()})

    inputs = preprocess.build_mining_inputs(
        {
            "students": pd.DataFrame({"student_id": ["S001"]}),
            "courses": tiny_courses,
            "enrollments": tiny_enrollments,
            "activity": tiny_activity,
        }
    )
    assert set(inputs) == {
        "transactions",
        "grade_matrix",
        "engagement_matrix",
        "prerequisite_map",
    }
    assert inputs["transactions"].shape == (3, 4)
    assert inputs["grade_matrix"].shape == (3, 4)


# ---------------------------------------------------------------------------
# Integration on the real generated dataset
# ---------------------------------------------------------------------------


def test_mining_inputs_on_generated_dataset(dataset):
    inputs = preprocess.build_mining_inputs(dataset)
    transactions = inputs["transactions"]
    grade_matrix = inputs["grade_matrix"]
    engagement_matrix = inputs["engagement_matrix"]

    n_students = len(dataset["students"])
    n_courses = len(dataset["courses"])
    assert transactions.shape == (n_students, n_courses)
    assert transactions.dtypes.eq(bool).all()
    assert grade_matrix.shape == (n_students, n_courses)
    assert engagement_matrix.shape == (n_students, n_courses)

    # Every basket item is a passed enrollment of that student.
    passed = dataset["enrollments"][
        (dataset["enrollments"]["completed"] == 1)
        & (dataset["enrollments"]["grade"].isin(config.PASSING_GRADES))
    ]
    for student_id, row in transactions.iterrows():
        expected = set(
            passed.loc[passed["student_id"] == student_id, "course_id"]
        )
        assert set(row.index[row]) == expected

    # Grade matrix has exactly one value per finished enrollment.
    finished = dataset["enrollments"][dataset["enrollments"]["completed"] == 1]
    assert grade_matrix.notna().sum().sum() == len(finished)

    # Every activity record yields one matrix cell. In-progress enrollments
    # added via page 7 have no activity rows by design, so coverage is
    # measured against activity, not enrollments.
    assert engagement_matrix.notna().sum().sum() == len(dataset["activity"])


def test_eligibility_on_generated_dataset(dataset):
    """No recommended candidate may have unmet prerequisites or be attempted."""
    courses = dataset["courses"]
    enrollments = dataset["enrollments"]
    prereq_map = build_prerequisite_map(courses)

    sample = dataset["students"]["student_id"].head(25)
    for student_id in sample:
        eligible = preprocess.eligible_courses_for_student(
            courses, enrollments, student_id
        )
        history = preprocess.student_course_history(enrollments, student_id)
        for course_id in eligible["course_id"]:
            assert not (
                prereq_map[course_id] - history["passed"]
            ), f"{student_id}: {course_id} has unmet prerequisites"
            assert course_id not in history["attempted"]
