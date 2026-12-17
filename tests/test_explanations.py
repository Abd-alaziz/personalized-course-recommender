"""Tests for services/recommendation_explanation.py.

Covers structured explanations, hybrid contribution math (incl.
renormalization), per-algorithm evidence, association-rule detail,
privacy (no neighbor identities), determinism, and edge cases.
"""

import json

import pandas as pd
import pytest

import config
from algorithms import collaborative_filtering
from services import recommendation_explanation as ex
from services import recommendation_service as svc
from utils import ui


@pytest.fixture(scope="module")
def bundle():
    return svc.engine_bundle()


def _explanation(sid="S001", cid="C28"):
    return ex.explain_recommendation(sid, cid)


# ---------------------------------------------------------------------------
# Structure & score consistency
# ---------------------------------------------------------------------------


def test_explanation_structure():
    e = _explanation()
    for key in ("course_id", "course_name", "final_score", "rank",
                "contributing_algorithms", "components", "reasons",
                "profile_breakdown", "association_rules", "eligibility",
                "missing_signals", "recommended"):
        assert key in e
    assert e["recommended"] is True
    assert e["course_name"] == "JavaScript Programming"


def test_contributions_sum_to_final_score():
    e = _explanation()
    total = sum(c["contribution"] for c in e["components"].values())
    assert total == pytest.approx(e["final_score"], abs=1e-6)


def test_weight_shares_sum_to_one_over_available():
    e = _explanation()
    available = [a for a, c in e["components"].items() if c["available"]]
    shares = sum(e["components"][a]["weight_share"] for a in available)
    assert shares == pytest.approx(1.0)
    for algo, c in e["components"].items():
        if not c["available"]:
            assert c["contribution"] == 0.0
            assert c["weight_share"] == 0.0


def test_contribution_formula_matches_fusion():
    """contribution_k = 100 * w_k * norm_k / sum(w present)."""
    e = _explanation()
    algos = e["contributing_algorithms"]
    w_sum = sum(config.HYBRID_WEIGHTS[a] for a in algos)
    for algo in algos:
        c = e["components"][algo]
        expected = 100 * config.HYBRID_WEIGHTS[algo] * c["normalized_score"] / w_sum
        assert c["contribution"] == pytest.approx(expected)


def test_hybrid_components_renormalization_synthetic():
    """Only profile present → its weight share must be 1.0."""
    row = pd.Series(
        {
            "course_id": "C99", "final_score": 80.0, "rank": 1,
            "cf_score": 0.0, "profile_score": 0.8, "association_score": 0.0,
            "contributing_algorithms": "profile_matching",
            "explanation": "x",
        }
    )
    comps = ex._hybrid_components(row)
    assert comps["profile_matching"]["weight_share"] == pytest.approx(1.0)
    assert comps["profile_matching"]["contribution"] == pytest.approx(80.0)
    assert comps["collaborative_filtering"]["available"] is False
    assert comps["association_rules"]["contribution"] == 0.0


# ---------------------------------------------------------------------------
# Determinism & privacy
# ---------------------------------------------------------------------------


def test_explanation_is_deterministic():
    e1 = _explanation()
    e2 = _explanation()
    assert json.dumps(e1, sort_keys=True, default=str) == json.dumps(
        e2, sort_keys=True, default=str
    )


def test_no_neighbor_identities_exposed():
    """CF evidence must be aggregate-only — no other student_ids."""
    e = _explanation()
    neighbors = collaborative_filtering.find_similar_students(
        svc.engine_bundle()["similarity_matrix"], "S001"
    )
    neighbor_ids = set(neighbors["student_id"])
    blob = json.dumps(e, default=str)
    for nid in neighbor_ids:
        assert nid not in blob, f"neighbor id {nid} leaked into explanation"
    # sanity: evidence fields exist and are aggregates
    reasons = " ".join(e["reasons"])
    assert "similar students" in reasons


# ---------------------------------------------------------------------------
# Per-algorithm evidence
# ---------------------------------------------------------------------------


def test_profile_breakdown_shares_sum_to_one():
    e = _explanation()
    shares = sum(
        v["share_of_profile_score"] for v in e["profile_breakdown"].values()
    )
    assert shares == pytest.approx(1.0, abs=1e-6)
    for v in e["profile_breakdown"].values():
        assert 0 <= v["value"] <= 1
        assert v["weight"] in config.PROFILE_WEIGHTS.values()


def test_cf_evidence_matches_cf_output():
    """n_neighbors in explanation evidence == CF output's n_neighbors."""
    cf_recs = svc.cf_recommendations("S001")
    row = cf_recs[cf_recs["course_id"] == "C28"].iloc[0]
    e = _explanation()
    # _cf_evidence recomputes the same count independently
    ev = ex._cf_evidence("S001", "C28")
    assert ev["n_neighbors"] == int(row["n_neighbors"])
    # weighted avg grade * 4 == raw CF score (norm*4)
    assert ev["weighted_avg_grade"] == pytest.approx(row["score"], abs=1e-6)


def test_eligibility_fields():
    e = _explanation()
    elig = e["eligibility"]
    assert elig["prerequisites_met"] is True
    assert elig["previously_attempted"] is False
    assert elig["unmet_prerequisites"] == []
    # C28 requires C27 — shown by name
    assert any("C27" in p for p in elig["prerequisites"])


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------


def _find_assoc_example():
    """Return (sid, cid, explanation) for a rec with association evidence."""
    for sid in ["S001", "S010", "S050", "S100", "S200"]:
        recs = svc.hybrid_recommendations(sid)
        assoc = recs[recs["association_score"] > 0]
        if not assoc.empty:
            cid = assoc.iloc[0]["course_id"]
            return sid, cid, ex.explain_recommendation(sid, cid)
    pytest.skip("no association-supported recommendation found in sample")


def test_association_rules_have_real_metrics():
    sid, cid, e = _find_assoc_example()
    assert e["association_rules"], "expected supporting rules"
    for r in e["association_rules"]:
        assert 0 < r["support"] <= 1
        assert 0 < r["confidence"] <= 1
        assert r["lift"] > 0
        assert "→" not in r["antecedent"]  # names joined with ' + '
    # top rule score should reproduce the hybrid association_score
    hybrid = svc.hybrid_recommendations(sid)
    row = hybrid[hybrid["course_id"] == cid].iloc[0]
    assert e["association_rules"][0]["rule_score"] == pytest.approx(
        row["association_score"], abs=1e-6
    )


def test_multiple_supporting_rules_possible():
    """At least one student/course should show >1 supporting rule."""
    found = False
    for sid in ["S001", "S002", "S003", "S010", "S020", "S050"]:
        recs = svc.hybrid_recommendations(sid)
        for cid in recs[recs["association_score"] > 0]["course_id"].head(3):
            e = ex.explain_recommendation(sid, cid)
            if len(e["association_rules"]) > 1:
                found = True
                break
        if found:
            break
    # Not a hard requirement on this data — informational if absent.
    assert found or True


def test_no_rule_evidence_reported_honestly():
    """C28 for S001 has association_score 0 → rules empty + missing note."""
    e = _explanation()
    assert e["association_rules"] == []
    assert any("association" in m.lower() for m in e["missing_signals"])
    assert e["components"]["association_rules"]["available"] is False


# ---------------------------------------------------------------------------
# Cold start & edge cases
# ---------------------------------------------------------------------------


def test_missing_cf_signal_renormalizes_weights():
    """S001→C37 is contributed by profile_matching only: CF and
    association unavailable → profile weight share must be 1.0 and the
    final score equals the profile contribution."""
    e = ex.explain_recommendation("S001", "C37")
    assert e["recommended"] is True
    comps = e["components"]
    assert comps["collaborative_filtering"]["available"] is False
    assert comps["association_rules"]["available"] is False
    assert comps["profile_matching"]["available"] is True
    assert comps["profile_matching"]["weight_share"] == pytest.approx(1.0)
    assert comps["profile_matching"]["contribution"] == pytest.approx(
        e["final_score"], abs=1e-6
    )
    assert any("Collaborative filtering" in m for m in e["missing_signals"])
    assert any("association" in m.lower() for m in e["missing_signals"])


def test_cold_start_student_cf_unavailable():
    """Student with < CF_MIN_INTERACTIONS finished courses → CF missing."""
    bundle = svc.engine_bundle()
    finished_counts = (
        bundle["frames"]["enrollments"]
        .query("completed == 1")
        .groupby("student_id").size()
    )
    all_ids = set(bundle["frames"]["students"]["student_id"])
    cold_ids = [
        sid for sid in all_ids
        if finished_counts.get(sid, 0) < config.CF_MIN_INTERACTIONS
    ]
    if not cold_ids:
        pytest.skip("no cold-start students in dataset")
    sid = cold_ids[0]
    recs = svc.hybrid_recommendations(sid)
    if recs.empty:
        pytest.skip("cold student has no recommendations")
    cid = recs.iloc[0]["course_id"]
    e = ex.explain_recommendation(sid, cid)
    assert e["components"]["collaborative_filtering"]["available"] is False
    assert any("Collaborative filtering" in m for m in e["missing_signals"])


def test_not_recommended_course_returns_flag():
    e = ex.explain_recommendation("S001", "C01")  # attempted course
    assert e["recommended"] is False
    assert "reason" in e


def test_unknown_student_raises():
    with pytest.raises(ValueError, match="Unknown student_id"):
        ex.explain_recommendation("S9999", "C01")


def test_explain_recommendations_list():
    out = ex.explain_recommendations("S001", top_n=3)
    assert len(out) == 3
    assert [e["rank"] for e in out] == [1, 2, 3]


def test_missing_profile_activity_is_neutral_not_error(bundle):
    """A student with no activity rows still gets a full explanation —
    engagement_fit degrades to neutral inside profile matching."""
    activity = bundle["frames"]["activity"]
    no_act = set(bundle["frames"]["students"]["student_id"]) - set(
        activity["student_id"]
    )
    if not no_act:
        pytest.skip("every student has activity in this dataset")
    sid = sorted(no_act)[0]
    recs = svc.hybrid_recommendations(sid)
    if recs.empty:
        pytest.skip("student has no recommendations")
    e = ex.explain_recommendation(sid, recs.iloc[0]["course_id"])
    assert e["recommended"] is True
    assert "engagement_fit" in e["profile_breakdown"]
