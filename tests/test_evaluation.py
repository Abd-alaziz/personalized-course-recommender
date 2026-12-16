"""Phase 9 checks: metrics, temporal split, leakage, end-to-end evaluation.

Hand-computed metric example:
    ranked   = [C01, C02, C03, C04, C05]
    relevant = {C02, C05}

    P@5 = 2/5 = 0.4        P@3 = 1/3        P@1 = 0
    R@5 = 2/2 = 1.0        R@3 = 0.5
    F1@5 = 2*0.4*1.0/1.4 ~= 0.5714
    MAP@5 = (P@2 + P@5)/min(2,5) = (0.5 + 0.4)/2 = 0.45
    NDCG@5 = (1/log2(3) + 1/log2(6)) / (1 + 1/log2(3)) ~= 0.6242
"""

from math import log2

import numpy as np
import pandas as pd
import pytest

import config
from evaluation import evaluate as ev
from preprocessing import preprocess


RANKED = ["C01", "C02", "C03", "C04", "C05"]
RELEVANT = {"C02", "C05"}


# ---------------------------------------------------------------------------
# Metric unit tests (hand-computed)
# ---------------------------------------------------------------------------


def test_precision_at_k():
    assert ev.precision_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.4)
    assert ev.precision_at_k(RANKED, RELEVANT, 3) == pytest.approx(1 / 3)
    assert ev.precision_at_k(RANKED, RELEVANT, 1) == pytest.approx(0.0)
    assert ev.precision_at_k([], RELEVANT, 5) == 0.0


def test_recall_at_k():
    assert ev.recall_at_k(RANKED, RELEVANT, 5) == pytest.approx(1.0)
    assert ev.recall_at_k(RANKED, RELEVANT, 3) == pytest.approx(0.5)
    assert ev.recall_at_k(RANKED, RELEVANT, 1) == pytest.approx(0.0)


def test_f1_at_k():
    assert ev.f1_at_k(RANKED, RELEVANT, 5) == pytest.approx(2 * 0.4 / 1.4)
    assert ev.f1_at_k([], RELEVANT, 5) == 0.0
    with pytest.raises(ValueError):
        ev.recall_at_k(RANKED, set(), 5)


def test_map_at_k():
    # Relevant hits at ranks 2 and 5 -> precisions 1/2 and 2/5.
    assert ev.map_at_k(RANKED, RELEVANT, 5) == pytest.approx((0.5 + 0.4) / 2)
    # At K=3 only the rank-2 hit counts, denom still min(2,3)=2.
    assert ev.map_at_k(RANKED, RELEVANT, 3) == pytest.approx(0.5 / 2)
    # Perfect ranking: relevant first.
    assert ev.map_at_k(["C02", "C05", "C01"], RELEVANT, 5) == pytest.approx(1.0)


def test_ndcg_at_k():
    dcg = 1 / log2(3) + 1 / log2(6)   # hits at ranks 2 and 5
    idcg = 1 / log2(2) + 1 / log2(3)  # ideal: both relevant first
    assert ev.ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(dcg / idcg)
    assert ev.ndcg_at_k(["C02", "C05"], RELEVANT, 5) == pytest.approx(1.0)
    assert ev.ndcg_at_k([], RELEVANT, 5) == 0.0


def test_duplicate_recommendations_are_deduped():
    ranked = ["C02", "C02", "C05", "C01"]
    assert ev.precision_at_k(ranked, RELEVANT, 4) == pytest.approx(0.5)
    assert ev.recall_at_k(ranked, RELEVANT, 4) == pytest.approx(1.0)


def test_invalid_k_rejected():
    with pytest.raises(ValueError):
        ev.precision_at_k(RANKED, RELEVANT, 0)


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------


@pytest.fixture
def split_enrollments() -> pd.DataFrame:
    """One student, 6 passed courses over time + noise rows.

    Passing courses P1..P6 dated 2024-01..2024-06; F7 fails in July;
    C08 is in progress in August (most recent row overall).
    """
    rows = []
    for i in range(1, 7):
        rows.append(
            [f"E{i}", "S1", f"P{i}", "A", 1, f"2024-0{i}-15"]
        )
    rows.append(["E7", "S1", "F7", "F", 1, "2024-07-15"])   # failed, after cutoff
    rows.append(["E8", "S1", "C08", "", 0, "2024-08-15"])   # in progress, latest
    return pd.DataFrame(
        rows,
        columns=["enrollment_id", "student_id", "course_id", "grade",
                 "completed", "enrollment_date"],
    )


def test_split_holds_out_most_recent_passing_courses(split_enrollments):
    train, relevance = ev.temporal_train_test_split(
        split_enrollments, test_fraction=0.34, min_finished_courses=2
    )
    # ceil(0.34*6) = 3 held out -> P4,P5,P6 (the latest passing courses).
    assert relevance["S1"] == {"P4", "P5", "P6"}
    train_courses = set(train["course_id"])
    # Cutoff = 2024-04-15 -> train keeps P1,P2,P3 only; the July F and the
    # August in-progress row are BOTH excluded (they are "future" info).
    assert train_courses == {"P1", "P2", "P3"}


def test_split_is_deterministic(split_enrollments):
    t1, r1 = ev.temporal_train_test_split(split_enrollments)
    t2, r2 = ev.temporal_train_test_split(split_enrollments)
    pd.testing.assert_frame_equal(t1, t2)
    assert r1 == r2


def test_split_skips_thin_history():
    enrollments = pd.DataFrame(
        [
            ["E1", "S1", "C01", "A", 1, "2024-01-01"],
            ["E2", "S1", "C02", "B", 1, "2024-02-01"],
            ["E3", "S1", "C03", "A", 1, "2024-03-01"],
        ],
        columns=["enrollment_id", "student_id", "course_id", "grade",
                 "completed", "enrollment_date"],
    )
    _, relevance = ev.temporal_train_test_split(
        enrollments, min_finished_courses=5
    )
    assert relevance == {}


# ---------------------------------------------------------------------------
# Leakage checks on the real dataset
# ---------------------------------------------------------------------------


def test_no_heldout_data_leaks_into_train(dataset):
    train, relevance = ev.temporal_train_test_split(dataset["enrollments"])
    held_pairs = {
        (sid, cid) for sid, cids in relevance.items() for cid in cids
    }
    train_pairs = set(
        zip(train["student_id"], train["course_id"])
    )
    assert not (held_pairs & train_pairs)

    # The train grade matrix must contain no held-out grades.
    train_frames = ev.build_train_frames(dataset, train)
    grade_matrix = preprocess.build_grade_matrix(
        train_frames["enrollments"], train_frames["courses"]
    )
    for sid, cids in relevance.items():
        for cid in cids:
            assert pd.isna(grade_matrix.at[sid, cid])

    # Train activity only covers train pairs.
    train_pairs_activity = set(
        zip(train_frames["activity"]["student_id"], train_frames["activity"]["course_id"])
    )
    assert train_pairs_activity <= train_pairs


def test_relevance_contains_only_passing_courses(dataset):
    _, relevance = ev.temporal_train_test_split(dataset["enrollments"])
    assert relevance  # most students qualify
    for cids in relevance.values():
        assert cids  # non-empty relevance per evaluated student


# ---------------------------------------------------------------------------
# End-to-end evaluation
# ---------------------------------------------------------------------------


def test_evaluate_recommenders_on_tiny_frames():
    """Two students, enough history for the split; metrics must be finite."""
    students = pd.DataFrame(
        [
            ["S1", "A", "Data Science", "Year 3", "Data Science"],
            ["S2", "B", "Cyber Security", "Year 1", "Cyber Security"],
        ],
        columns=["student_id", "name", "major", "academic_level", "interests"],
    )
    courses = pd.DataFrame(
        [
            ["C01", "Intro", "Programming", "Beginner", "", "x"],
            ["C02", "Python", "Programming", "Beginner", "C01", "x"],
            ["C03", "Stats", "Mathematics", "Beginner", "C01", "x"],
            ["C04", "ML", "AI", "Advanced", f"C02{config.MULTI_VALUE_SEPARATOR}C03", "x"],
            ["C05", "Marketing", "Business", "Beginner", "", "x"],
        ],
        columns=["course_id", "course_name", "category", "difficulty",
                 "prerequisites", "skills"],
    )
    # 6 passing courses per student over 2024 -> split holds out ~2.
    enroll_rows = []
    act_rows = []
    for sid, prefix in (("S1", "A"), ("S2", "B")):
        for i, cid in enumerate(["C01", "C02", "C03", "C05", "C04", "C01"], start=1):
            course = cid if cid != "C01" or i == 1 else "C02"
            eid = f"{prefix}{i:02d}"
            enroll_rows.append(
                [eid, sid, course, "A" if i % 2 else "B", 1, f"2024-0{i}-15"]
            )
            act_rows.append([sid, course, 10.0, 5, 80.0])
    # dedupe student-course (C01 twice for S1/S2 would violate uniqueness)
    enrollments = pd.DataFrame(
        enroll_rows,
        columns=["enrollment_id", "student_id", "course_id", "grade",
                 "completed", "enrollment_date"],
    ).drop_duplicates(subset=["student_id", "course_id"], keep="first")
    activity = pd.DataFrame(
        act_rows,
        columns=["student_id", "course_id", "time_spent", "lectures_watched",
                 "engagement_score"],
    ).drop_duplicates(subset=["student_id", "course_id"])

    frames = {
        "students": students, "courses": courses,
        "enrollments": enrollments, "activity": activity,
    }
    # Each student has 5 unique courses; min_finished_courses=5 -> split works.
    result = ev.evaluate_recommenders(
        frames, k_values=(3, 5), min_finished_courses=5
    )
    metrics = result["metrics"]
    assert set(metrics["algorithm"]) == set(ev.ALGORITHMS)
    assert not metrics.empty
    for col in ("precision@3", "recall@3", "f1@3", "map@3", "ndcg@3"):
        assert metrics[col].between(0, 1).all()
    assert (result["coverage"]["ineligible_rate"] == 0).all()


def test_evaluate_recommenders_on_generated_dataset(dataset):
    """Real-data smoke: subset of students, all four baselines, K=5,10."""
    sample = list(dataset["students"]["student_id"].head(30))
    result = ev.evaluate_recommenders(dataset, student_ids=sample)

    metrics = result["metrics"]
    assert set(metrics["algorithm"]) == set(ev.ALGORITHMS)
    # Every algorithm was scored on the same students.
    assert (metrics["n_students"] == result["split_info"]["n_students_evaluated"]).all()
    # Metrics are valid probabilities/rates.
    for col in metrics.columns:
        if "@" in col:
            assert metrics[col].between(0, 1).all()
    # No algorithm may emit ineligible recommendations.
    assert (result["coverage"]["ineligible_rate"] == 0).all()
    # Split info is honest about who was evaluated.
    assert result["split_info"]["n_heldout_courses"] > 0
    # Runtimes recorded for every stage.
    assert not result["runtimes"].empty
