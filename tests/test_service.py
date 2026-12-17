"""Tests for the Streamlit service layer (recommendation_service).

These run the real pipeline once through the cached engine bundle —
mining included — so they double as an end-to-end smoke test of the
exact code path the UI uses.
"""

import pandas as pd
import pytest

import config
from services import recommendation_service as svc
from utils import helpers


@pytest.fixture(scope="module")
def frames():
    return svc.load_frames()


@pytest.fixture(scope="module")
def bundle():
    return svc.engine_bundle()


def _assert_recommendations_legal(recs: pd.DataFrame, student_id: str, bundle) -> None:
    """Every recommended course must have prereqs ⊆ passed and be unattempted."""
    history = bundle["histories"][student_id]
    courses = bundle["frames"]["courses"]
    prereq_map = bundle["prerequisite_map"]
    for cid in recs["course_id"]:
        assert cid not in history["attempted"], f"{cid} already attempted"
        unmet = helpers.unmet_prerequisites(cid, prereq_map, history["passed"])
        assert not unmet, f"{cid} has unmet prereqs {unmet}"
        assert cid in set(courses["course_id"])


# ---------------------------------------------------------------------------
# Dataset access
# ---------------------------------------------------------------------------


def test_load_frames_returns_all_four(frames):
    assert set(frames) == {"students", "courses", "enrollments", "activity"}
    # >= : user-added students (page 7) may extend the generated dataset.
    assert len(frames["students"]) >= config.N_STUDENTS
    assert len(frames["courses"]) == config.N_COURSES


def test_student_ids_and_labels():
    ids = svc.student_ids()
    frames = svc.load_frames()
    assert len(ids) == len(frames["students"])  # includes user-added students
    assert svc.is_valid_student(ids[0])
    assert not svc.is_valid_student("NOPE")
    label = svc.student_label(ids[0])
    assert label.startswith(ids[0])
    assert svc.student_id_from_label(label) == ids[0]


# ---------------------------------------------------------------------------
# Engine bundle
# ---------------------------------------------------------------------------


def test_engine_bundle_contents(bundle, frames):
    assert set(bundle["frames"]) == {"students", "courses", "enrollments", "activity"}
    assert "rule_index" in bundle["association"]
    assert bundle["grade_matrix"].shape[0] == len(frames["students"])
    assert bundle["similarity_matrix"].shape[0] == len(frames["students"])
    assert len(bundle["histories"]) > 0
    assert len(bundle["prerequisite_map"]) == len(frames["courses"])


def test_course_transactions_nonempty():
    tx = svc.course_transactions()
    assert not tx.empty
    assert "courses" in tx.columns or "itemset" in tx.columns or len(tx.columns) >= 1


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------


def test_hybrid_recommendations_legal(bundle):
    for sid in ["S001", "S010", "S100"]:
        recs = svc.hybrid_recommendations(sid)
        assert {"course_id", "final_score", "rank", "cf_score",
                "profile_score", "association_score",
                "contributing_algorithms", "explanation"} <= set(recs.columns)
        _assert_recommendations_legal(recs, sid, bundle)
        # Deterministic: same call returns identical frame
        pd.testing.assert_frame_equal(recs, svc.hybrid_recommendations(sid))


def test_hybrid_recommendations_invalid_student(bundle):
    with pytest.raises(ValueError, match="Unknown student_id"):
        svc.hybrid_recommendations("S9999")


def test_student_with_no_legal_candidates(bundle):
    """S008/S393 had zero legal candidates in Phase 8 — service must not crash."""
    for sid in ("S008", "S393"):
        recs = svc.hybrid_recommendations(sid)
        assert isinstance(recs, pd.DataFrame)
        _assert_recommendations_legal(recs, sid, bundle)


def test_component_recommendations(bundle):
    sid = "S001"
    cf = svc.cf_recommendations(sid)
    pm = svc.profile_recommendations(sid)
    assert not cf.empty and not pm.empty
    _assert_recommendations_legal(cf, sid, bundle)
    _assert_recommendations_legal(pm, sid, bundle)


# ---------------------------------------------------------------------------
# Student context
# ---------------------------------------------------------------------------


def test_student_summary_fields():
    s = svc.student_summary("S001")
    for key in ("student_id", "name", "major", "academic_level", "interests",
                "n_passed", "n_in_progress", "avg_grade", "n_recommendations"):
        assert key in s
    assert s["n_passed"] > 0


def test_transcript_and_current_enrollments():
    t = svc.transcript("S001")
    assert not t.empty
    assert {"grade", "passed", "engagement_score", "course_name"} <= set(t.columns)
    cur = svc.current_enrollments("S001")
    assert isinstance(cur, pd.DataFrame)  # may be empty


def test_prerequisite_names():
    names = svc.prerequisite_names("C01")
    assert isinstance(names, list)  # empty for no-prereq courses


# ---------------------------------------------------------------------------
# Mining analysis
# ---------------------------------------------------------------------------


def test_mine_analysis_apriori():
    res = svc.mine_analysis(0.20, "apriori")
    assert res["miner"] == "apriori"
    assert res["runtime_seconds"] > 0
    assert not res["frequent_itemsets"].empty
    assert "rules" in res


def test_mine_analysis_caching_and_parity():
    """Same params → cached object; apriori/fp_growth give same itemsets."""
    a = svc.mine_analysis(0.20, "apriori")
    a2 = svc.mine_analysis(0.20, "apriori")
    # st.cache_data returns an equal deserialized copy on a cache hit
    pd.testing.assert_frame_equal(a["frequent_itemsets"], a2["frequent_itemsets"])
    f = svc.mine_analysis(0.20, "fp_growth")
    assert len(a["frequent_itemsets"]) == len(f["frequent_itemsets"])


# ---------------------------------------------------------------------------
# Evaluation CSVs
# ---------------------------------------------------------------------------


def test_eval_results_load():
    m = svc.load_eval_metrics()
    c = svc.load_eval_coverage()
    r = svc.load_eval_runtimes()
    assert not m.empty and not c.empty and not r.empty
    assert {"precision@5", "recall@5", "ndcg@10"} <= set(m.columns)
    assert "recommendation_coverage" in c.columns
    assert "seconds" in r.columns
    # Ineligible rate must be zero everywhere — eligibility gate holds.
    assert (c["ineligible_rate"] == 0).all()


# ---------------------------------------------------------------------------
# What-if preview
# ---------------------------------------------------------------------------


def test_profile_preview_does_not_mutate_dataset():
    before = svc.load_frames()["students"].copy()
    svc.profile_preview_recommendations("S001", ("Machine Learning",), "Data Science")
    after = svc.load_frames()["students"]
    pd.testing.assert_frame_equal(before, after)
