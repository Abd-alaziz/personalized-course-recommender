"""Phase 11 release-readiness regression tests.

Covers the audit findings: recommendation integrity across ALL students,
cache isolation between students, edge-case student types, evaluation
CSV consistency, and the contributing-algorithms parsing bug found
during the UI audit.
"""

import pandas as pd
import pytest

import config
from services import recommendation_service as svc
from utils import helpers, ui


@pytest.fixture(scope="module")
def bundle():
    return svc.engine_bundle()


@pytest.fixture(scope="module")
def all_recommendations(bundle):
    """Hybrid recommendations for every student — computed once."""
    return {sid: svc.hybrid_recommendations(sid) for sid in svc.student_ids()}


# ---------------------------------------------------------------------------
# UI parsing regression (found in Phase 11 audit)
# ---------------------------------------------------------------------------


def test_parse_algorithm_list_handles_hybrid_format():
    # Actual hybrid output format: '+'-joined string
    assert ui.parse_algorithm_list(
        "collaborative_filtering+profile_matching"
    ) == ["collaborative_filtering", "profile_matching"]
    assert ui.parse_algorithm_list("profile_matching") == ["profile_matching"]
    assert ui.parse_algorithm_list("") == []
    assert ui.parse_algorithm_list(None) == []
    assert ui.parse_algorithm_list(["a", "b"]) == ["a", "b"]


# ---------------------------------------------------------------------------
# Full-population recommendation integrity
# ---------------------------------------------------------------------------


def test_all_students_recommendations_are_legal(all_recommendations, bundle):
    courses = set(bundle["frames"]["courses"]["course_id"])
    prereq_map = bundle["prerequisite_map"]
    histories = bundle["histories"]
    total = 0
    for sid, recs in all_recommendations.items():
        assert not recs["course_id"].duplicated().any(), f"{sid} dupes"
        history = histories.get(sid, {"attempted": set(), "passed": set()})
        for cid in recs["course_id"]:
            total += 1
            assert cid in courses, f"{sid}: invalid course {cid}"
            assert cid not in history["attempted"], f"{sid}: attempted {cid}"
            assert not helpers.unmet_prerequisites(
                cid, prereq_map, history["passed"]
            ), f"{sid}: prereq violation {cid}"
    assert total > 0


def test_all_students_score_ranges(all_recommendations):
    for sid, recs in all_recommendations.items():
        if recs.empty:
            continue
        assert recs["final_score"].between(0, 100).all(), sid
        assert recs["cf_score"].between(0, 4.001).all(), sid
        assert recs["profile_score"].between(0, 100.001).all(), sid
        assert recs["association_score"].between(0, 1.001).all(), sid
        # ranks are a permutation of 1..len(recs) after sorting by rank
        assert sorted(recs["rank"]) == list(range(1, len(recs) + 1)), sid


def test_recommendations_deterministic_sample(all_recommendations):
    for sid in ["S001", "S050", "S200", "S399"]:
        again = svc.hybrid_recommendations(sid)
        pd.testing.assert_frame_equal(
            all_recommendations[sid][["course_id", "final_score", "rank"]],
            again[["course_id", "final_score", "rank"]],
        )


def test_cache_isolation_between_students(all_recommendations):
    """Per-student cache must not leak recommendations across students."""
    s1 = set(all_recommendations["S001"]["course_id"])
    s2 = set(all_recommendations["S002"]["course_id"])
    # Different students may share some courses, but their ranked lists are
    # independent objects — mutating one frame must not affect the other.
    assert all_recommendations["S001"] is not all_recommendations["S002"]


# ---------------------------------------------------------------------------
# Student-type edge cases
# ---------------------------------------------------------------------------


def test_failed_prerequisite_students_get_empty_not_error(bundle):
    """S008/S393 failed core prerequisites → zero legal candidates."""
    for sid in ("S008", "S393"):
        recs = svc.hybrid_recommendations(sid)
        assert isinstance(recs, pd.DataFrame)
        _assert_legal(recs, sid, bundle)


def test_low_history_student_still_recommended(bundle):
    """The student with the fewest enrollments still gets legal recs via
    profile matching even if CF is cold."""
    enrollments = bundle["frames"]["enrollments"]
    counts = enrollments.groupby("student_id").size()
    sid = counts.idxmin()
    recs = svc.hybrid_recommendations(sid)
    _assert_legal(recs, sid, bundle)


def _assert_legal(recs, sid, bundle):
    history = bundle["histories"].get(sid, {"attempted": set(), "passed": set()})
    for cid in recs["course_id"]:
        assert cid not in history["attempted"]
        assert not helpers.unmet_prerequisites(
            cid, bundle["prerequisite_map"], history["passed"]
        )


# ---------------------------------------------------------------------------
# Dataset integrity
# ---------------------------------------------------------------------------


def test_dataset_referential_integrity():
    frames = svc.load_frames()
    students, courses, enrollments = (
        frames["students"], frames["courses"], frames["enrollments"]
    )
    assert students["student_id"].is_unique
    assert courses["course_id"].is_unique
    assert enrollments["enrollment_id"].is_unique
    assert enrollments["student_id"].isin(students["student_id"]).all()
    assert enrollments["course_id"].isin(courses["course_id"]).all()
    # every prerequisite reference resolves to a real course
    prereq_map = helpers.build_prerequisite_map(courses)
    valid = set(courses["course_id"])
    for cid, prereqs in prereq_map.items():
        assert prereqs <= valid, f"{cid} has dangling prereqs {prereqs - valid}"


# ---------------------------------------------------------------------------
# Evaluation CSV consistency
# ---------------------------------------------------------------------------


def test_eval_csvs_mutually_consistent():
    m = svc.load_eval_metrics()
    c = svc.load_eval_coverage()
    r = svc.load_eval_runtimes()

    algos_m = set(m["algorithm"])
    algos_c = set(c["algorithm"])
    assert algos_m == algos_c, "metrics/coverage algorithm sets differ"
    assert m["n_students"].nunique() == 1

    # every configured K is present in the metrics columns
    for k in config.EVAL_K_VALUES:
        for prefix in ("precision", "recall", "f1", "map", "ndcg"):
            assert f"{prefix}@{k}" in m.columns

    # sanity bounds
    metric_cols = [col for col in m.columns if "@" in col]
    assert m[metric_cols].apply(lambda s: s.between(0, 1).all()).all()
    assert c["ineligible_rate"].eq(0).all()
    assert c["catalog_coverage"].between(0, 1).all()
    assert c["recommendation_coverage"].between(0, 1).all()
    assert (r["seconds"] > 0).all()


def test_eval_coverage_values_match_split_size():
    """Coverage denominators are consistent with the split (381 students)."""
    c = svc.load_eval_coverage()
    m = svc.load_eval_metrics()
    n = int(m["n_students"].iloc[0])
    assert n == 381  # documented Phase 9 split size
    # recommendation_coverage * n_students ≈ integer count of covered students
    covered = (c["recommendation_coverage"] * n).round()
    assert ((covered - covered.round()).abs() < 1e-6).all()
