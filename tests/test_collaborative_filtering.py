"""Phase 6 checks: user-based collaborative filtering.

Hand-computed fixture (grade points from config.CF_GRADE_SCALE: A=4,B=3,C=2):

    courses: C01 Intro, C02 Python<-C01, C03 Stats<-C01,
             C04 ML<-C02+C03, C05 Marketing
    S001 passed C01(A),C02(B)          -> vector [4,3,0,0,0]
    S002 passed C01(A),C02(A),C03(B),C05(A) -> [4,4,3,0,4]
    S003 passed C01(A),C03(C),C05(B)   -> [4,0,2,0,3]
    S004 passed C01(A) only            -> [4,0,0,0,0]  (below min_interactions=2)
    S005 C01 in progress               -> all missing

cosine(S001,S002) = 28 / (5*sqrt(57))  ~= 0.7418
cosine(S001,S003) = 16 / (5*sqrt(29))  ~= 0.5943

S001 candidates: C03 (prereq C01 met) and C05; C04 needs C03 (not passed),
C01/C02 already attempted.
  score(C05) = (0.7418*4 + 0.5943*3) / (0.7418+0.5943) ~= 3.556
  score(C03) = (0.7418*3 + 0.5943*2) / (0.7418+0.5943) ~= 2.555
"""

import numpy as np
import pandas as pd
import pytest

import config
from algorithms import collaborative_filtering as cf
from preprocessing import preprocess


@pytest.fixture
def courses() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["C01", "Intro", "Programming", "Beginner", "", "x"],
            ["C02", "Python", "Programming", "Beginner", "C01", "x"],
            ["C03", "Stats", "Math", "Beginner", "C01", "x"],
            ["C04", "ML", "AI", "Advanced", f"C02{config.MULTI_VALUE_SEPARATOR}C03", "x"],
            ["C05", "Marketing", "Business", "Beginner", "", "x"],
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
        # student, course, grade, completed
        ["S001", "C01", "A", 1],
        ["S001", "C02", "B", 1],
        ["S002", "C01", "A", 1],
        ["S002", "C02", "A", 1],
        ["S002", "C03", "B", 1],
        ["S002", "C05", "A", 1],
        ["S003", "C01", "A", 1],
        ["S003", "C03", "C", 1],
        ["S003", "C05", "B", 1],
        ["S004", "C01", "A", 1],
        ["S005", "C01", "", 0],
    ]
    return pd.DataFrame(
        rows,
        columns=["student_id", "course_id", "grade", "completed"],
    ).assign(enrollment_date="2025-09-01")


@pytest.fixture
def grade_matrix(enrollments, courses) -> pd.DataFrame:
    return preprocess.build_grade_matrix(enrollments, courses)


@pytest.fixture
def similarity(grade_matrix) -> pd.DataFrame:
    return cf.calculate_student_similarity(grade_matrix, min_interactions=2)


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------


def test_similarity_matches_hand_calculation(grade_matrix, similarity):
    expected_12 = 28 / (5 * np.sqrt(57))
    expected_13 = 16 / (5 * np.sqrt(29))

    assert similarity.loc["S001", "S002"] == pytest.approx(expected_12)
    assert similarity.loc["S001", "S003"] == pytest.approx(expected_13)
    assert similarity.loc["S001", "S001"] == pytest.approx(1.0)
    # Symmetric.
    assert similarity.loc["S002", "S001"] == pytest.approx(expected_12)


def test_min_interactions_zeroes_low_history_students(grade_matrix):
    similarity = cf.calculate_student_similarity(grade_matrix, min_interactions=2)
    # S004 has 1 finished course, S005 has 0 -> fully zeroed rows/cols.
    assert (similarity.loc["S004"] == 0).all()
    assert (similarity.loc["S005"] == 0).all()
    assert (similarity["S004"] == 0).all()
    # S001-S003 form a normal similarity block.
    assert similarity.loc["S002", "S003"] > 0


def test_min_interactions_must_be_positive(grade_matrix):
    with pytest.raises(ValueError):
        cf.calculate_student_similarity(grade_matrix, min_interactions=0)
    with pytest.raises(ValueError):
        cf.calculate_student_similarity(grade_matrix, min_interactions="2")


def test_empty_grade_matrix(grade_matrix):
    empty = grade_matrix.iloc[0:0, 0:0]
    sim = cf.calculate_student_similarity(empty)
    assert sim.empty


# ---------------------------------------------------------------------------
# Neighbor finding
# ---------------------------------------------------------------------------


def test_find_similar_students_orders_and_excludes_self(similarity):
    neighbors = cf.find_similar_students(similarity, "S001")
    assert neighbors["student_id"].tolist() == ["S002", "S003"]
    assert neighbors["similarity"].is_monotonic_decreasing
    assert "S001" not in neighbors["student_id"].values


def test_find_similar_students_top_k(similarity):
    neighbors = cf.find_similar_students(similarity, "S001", top_k=1)
    assert neighbors["student_id"].tolist() == ["S002"]


def test_find_similar_students_unknown_id(similarity):
    with pytest.raises(ValueError):
        cf.find_similar_students(similarity, "S999")


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------


def _recommend(student_id, grade_matrix, similarity, courses, enrollments, **kw):
    return cf.recommend_courses_for_student(
        student_id, grade_matrix, similarity, courses, enrollments, **kw
    )


def test_recommendations_match_hand_calculation(
    grade_matrix, similarity, courses, enrollments
):
    recs = _recommend("S001", grade_matrix, similarity, courses, enrollments)

    assert list(recs.columns) == cf.RECOMMENDATION_COLUMNS
    assert recs["course_id"].tolist() == ["C05", "C03"]
    assert recs["rank"].tolist() == [1, 2]

    sim12 = 28 / (5 * np.sqrt(57))
    sim13 = 16 / (5 * np.sqrt(29))
    denom = sim12 + sim13
    expected_c05 = (sim12 * 4 + sim13 * 3) / denom
    expected_c03 = (sim12 * 3 + sim13 * 2) / denom

    assert recs.loc[recs["course_id"] == "C05", "score"].iloc[0] == pytest.approx(
        expected_c05
    )
    assert recs.loc[recs["course_id"] == "C03", "score"].iloc[0] == pytest.approx(
        expected_c03
    )
    assert (recs["n_neighbors"] == 2).all()


def test_attempted_courses_never_recommended(
    grade_matrix, similarity, courses, enrollments
):
    recs = _recommend("S001", grade_matrix, similarity, courses, enrollments)
    # C01, C02 attempted; C04 blocked by unmet prerequisite C03.
    assert not {"C01", "C02", "C04"} & set(recs["course_id"])


def test_student_with_in_progress_only_gets_no_cf_recs(
    grade_matrix, similarity, courses, enrollments
):
    # S005 has an in-progress attempt -> zero similarity -> no neighbors.
    recs = _recommend("S005", grade_matrix, similarity, courses, enrollments)
    assert recs.empty
    assert list(recs.columns) == cf.RECOMMENDATION_COLUMNS


def test_student_below_min_interactions_gets_no_recs(
    grade_matrix, similarity, courses, enrollments
):
    # S004 has only 1 finished course (< min_interactions=2).
    recs = _recommend("S004", grade_matrix, similarity, courses, enrollments)
    assert recs.empty


def test_unknown_student_raises(grade_matrix, similarity, courses, enrollments):
    with pytest.raises(ValueError):
        _recommend("S999", grade_matrix, similarity, courses, enrollments)


def test_top_k_limits_recommendations(
    grade_matrix, similarity, courses, enrollments
):
    recs = _recommend(
        "S001", grade_matrix, similarity, courses, enrollments, top_k=1
    )
    assert recs["course_id"].tolist() == ["C05"]


def test_recommendations_are_deterministic(
    grade_matrix, similarity, courses, enrollments
):
    first = _recommend("S001", grade_matrix, similarity, courses, enrollments)
    second = _recommend("S001", grade_matrix, similarity, courses, enrollments)
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Batch pipeline
# ---------------------------------------------------------------------------


def test_run_collaborative_filtering_batch(enrollments, courses):
    frames = {
        "students": pd.DataFrame(
            {"student_id": [f"S{i:03d}" for i in range(1, 6)]}
        ),
        "courses": courses,
        "enrollments": enrollments,
        # CF never reads activity, but _validate_frames requires the table.
        "activity": pd.DataFrame(
            columns=["student_id", "course_id", "time_spent", "lectures_watched", "engagement_score"]
        ),
    }
    result = cf.run_collaborative_filtering(frames, min_interactions=2)

    sim = result["similarity_matrix"]
    assert list(sim.index) == ["S001", "S002", "S003", "S004", "S005"]

    recs = result["recommendations"]
    assert list(recs.columns) == [
        "student_id",
        "course_id",
        "score",
        "rank",
        "n_neighbors",
    ]
    # With min_interactions=2, S001..S003 have enough history.
    assert set(recs["student_id"]) <= {"S001", "S002", "S003"}
    s001 = recs[recs["student_id"] == "S001"]
    assert s001["course_id"].tolist() == ["C05", "C03"]


def test_batch_uses_default_min_interactions(enrollments, courses):
    """config.CF_MIN_INTERACTIONS=3 excludes S001 (only 2 finished courses)."""
    frames = {
        "students": pd.DataFrame({"student_id": [f"S{i:03d}" for i in range(1, 6)]}),
        "courses": courses,
        "enrollments": enrollments,
        "activity": pd.DataFrame(
            columns=["student_id", "course_id", "time_spent", "lectures_watched", "engagement_score"]
        ),
    }
    recs = cf.run_collaborative_filtering(frames)["recommendations"]
    assert "S001" not in set(recs["student_id"])
    assert "S004" not in set(recs["student_id"])
    assert "S005" not in set(recs["student_id"])


def test_run_collaborative_filtering_unknown_ids(enrollments, courses):
    frames = {
        "students": pd.DataFrame({"student_id": ["S001"]}),
        "courses": courses,
        "enrollments": enrollments,
        "activity": pd.DataFrame(
            columns=["student_id", "course_id", "time_spent", "lectures_watched", "engagement_score"]
        ),
    }
    with pytest.raises(ValueError):
        cf.run_collaborative_filtering(frames, student_ids=["S999"])


# ---------------------------------------------------------------------------
# Integration on the real dataset
# ---------------------------------------------------------------------------


def test_collaborative_filtering_on_generated_dataset(dataset):
    from utils.helpers import build_prerequisite_map

    result = cf.run_collaborative_filtering(dataset)
    recs = result["recommendations"]
    assert not recs.empty
    assert list(recs.columns) == [
        "student_id",
        "course_id",
        "score",
        "rank",
        "n_neighbors",
    ]

    # Scores are similarity-weighted grade points: bounded by the grade scale.
    assert recs["score"].between(0, 4.0).all()
    assert (recs["n_neighbors"] > 0).all()
    # Ranks are 1..K per student with no gaps.
    for _, group in recs.groupby("student_id"):
        assert group["rank"].tolist() == list(range(1, len(group) + 1))

    # Every recommendation respects prerequisites and prior attempts.
    prereq_map = build_prerequisite_map(dataset["courses"])
    histories = preprocess.build_course_histories(dataset["enrollments"])
    for row in recs.itertuples(index=False):
        history = histories[row.student_id]
        assert row.course_id not in history["attempted"]
        assert prereq_map[row.course_id] <= history["passed"]

    # Students below CF_MIN_INTERACTIONS get no CF recommendations.
    finished_counts = (
        dataset["enrollments"][dataset["enrollments"]["completed"] == 1]
        .groupby("student_id")
        .size()
    )
    low_history = set(finished_counts[finished_counts < config.CF_MIN_INTERACTIONS].index)
    assert not (set(recs["student_id"]) & low_history)
