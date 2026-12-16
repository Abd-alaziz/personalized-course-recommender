"""Phase 8 checks: hybrid fusion, normalization, cold start, legality.

Hand-computed fusion example (weights: CF 0.40, assoc 0.35, profile 0.25):

    cf_recs      : C_A score 4.0 -> norm 1.00 ; C_B score 2.0 -> norm 0.50
    profile_recs : C_A score 80  -> norm 0.80 ; C_B score 50 -> norm 0.50
                   C_C score 100 -> norm 1.00
    assoc_scores : {C_A: 0.6, C_C: 0.9}
    legal        : {C_A, C_B, C_C}

    C_A: all three -> (0.40*1.00 + 0.35*0.60 + 0.25*0.80) / 1.00 = 0.81 -> 81.0
    C_C: assoc+profile -> (0.35*0.90 + 0.25*1.00) / 0.60 = 0.9417 -> 94.17
    C_B: cf+profile -> (0.40*0.50 + 0.25*0.50) / 0.65 = 0.50 -> 50.0
    (missing components drop out and weights renormalize — see the
    assoc-only C_X case in test_missing_component_does_not_penalize_score)

    Expected order: C_C (94.17) > C_A (81) > C_B (50).
"""

import numpy as np
import pandas as pd
import pytest

import config
from algorithms import hybrid_recommender as hyb

SEP = config.MULTI_VALUE_SEPARATOR


def _cf_recs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "course_id": ["C_A", "C_B"],
            "score": [4.0, 2.0],
            "rank": [1, 2],
            "n_neighbors": [3, 2],
        }
    )


def _profile_recs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "course_id": ["C_A", "C_B", "C_C"],
            "score": [80.0, 50.0, 100.0],
            "rank": [1, 2, 3],
            "interest_match": [1.0, 0.0, 1.0],
            "major_match": [1.0, 0.0, 1.0],
            "level_difficulty_fit": [1.0, 1.0, 1.0],
            "performance_fit": [0.8, 0.5, 1.0],
            "engagement_fit": [0.9, 0.5, 1.0],
        }
    )


# ---------------------------------------------------------------------------
# Fusion unit tests (hand-computed)
# ---------------------------------------------------------------------------


def test_fusion_matches_hand_calculation():
    result = hyb.fuse_student_recommendations(
        _cf_recs(),
        _profile_recs(),
        {"C_A": 0.6, "C_C": 0.9},
        {"C_A", "C_B", "C_C"},
    )
    assert result["course_id"].tolist() == ["C_C", "C_A", "C_B"]
    assert result["final_score"].tolist() == pytest.approx([94.1667, 81.0, 50.0])
    assert result["rank"].tolist() == [1, 2, 3]

    by_id = result.set_index("course_id")
    assert by_id.loc["C_A", "cf_score"] == pytest.approx(1.0)
    assert by_id.loc["C_A", "profile_score"] == pytest.approx(0.8)
    assert by_id.loc["C_A", "association_score"] == pytest.approx(0.6)
    assert by_id.loc["C_C", "association_score"] == pytest.approx(0.9)
    # C_C is assoc+profile (profile score 100 -> norm 1.0); CF is absent -> 0.0.
    assert by_id.loc["C_C", "cf_score"] == pytest.approx(0.0)
    assert by_id.loc["C_C", "profile_score"] == pytest.approx(1.0)


def test_contributing_algorithms_lists_only_present_signals():
    result = hyb.fuse_student_recommendations(
        _cf_recs(), _profile_recs(), {"C_A": 0.6, "C_C": 0.9},
        {"C_A", "C_B", "C_C"},
    ).set_index("course_id")
    assert result.loc["C_A", "contributing_algorithms"] == (
        "collaborative_filtering+association_rules+profile_matching"
    )
    assert result.loc["C_C", "contributing_algorithms"] == (
        "association_rules+profile_matching"
    )
    assert result.loc["C_B", "contributing_algorithms"] == (
        "collaborative_filtering+profile_matching"
    )
    assert "strongest" in result.loc["C_A", "explanation"]


def test_missing_component_does_not_penalize_score():
    """Assoc-only course scores its raw normalized value, not w*score."""
    result = hyb.fuse_student_recommendations(
        pd.DataFrame(columns=["course_id", "score"]),
        pd.DataFrame(columns=["course_id", "score"]),
        {"C_X": 0.9},
        {"C_X"},
    )
    assert result["final_score"].iloc[0] == pytest.approx(90.0)


def test_illegal_candidates_are_filtered():
    """Association rules may suggest ineligible/attempted courses — the
    shared legal gate removes them regardless of source."""
    result = hyb.fuse_student_recommendations(
        _cf_recs(),
        _profile_recs(),
        {"C_A": 0.6, "C_ILLEGAL": 0.99},
        {"C_A", "C_B", "C_C"},  # C_ILLEGAL not legal
    )
    assert "C_ILLEGAL" not in set(result["course_id"])


def test_empty_inputs_return_empty_frame():
    empty_cf = pd.DataFrame(columns=["course_id", "score"])
    empty_profile = pd.DataFrame(columns=["course_id", "score"])
    result = hyb.fuse_student_recommendations(empty_cf, empty_profile, {}, set())
    assert result.empty
    assert list(result.columns) == hyb.RECOMMENDATION_COLUMNS


# ---------------------------------------------------------------------------
# Rule scoring and index
# ---------------------------------------------------------------------------


def test_rule_score_uses_confidence_lift_support():
    # 0.8 * (3/4) * 0.5 = 0.30
    assert hyb._rule_score(0.8, 3.0, 0.5) == pytest.approx(0.30)
    # lift=1 -> factor 0.5; lift->inf -> factor ->1 (monotonic, bounded)
    assert hyb._rule_score(1.0, 1.0, 1.0) == pytest.approx(0.5)
    assert hyb._rule_score(1.0, 100.0, 1.0) == pytest.approx(100 / 101)


def _rules_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # antecedents, consequents, support, confidence, lift, leverage, conviction
            [frozenset({"C01"}), frozenset({"C02"}), 0.5, 0.8, 3.0, 0.0, 1.0],
            [frozenset({"C01"}), frozenset({"C03"}), 0.4, 0.6, 2.0, 0.0, 1.0],
            [frozenset({"C01", "C02"}), frozenset({"C04"}), 0.3, 0.7, 2.5, 0.0, 1.0],
            [frozenset({"C01", "C02", "C03"}), frozenset({"C05"}), 0.2, 0.9, 4.0, 0.0, 1.0],
            # weaker duplicate rule for same (ant, cons) -> max wins
            [frozenset({"C01"}), frozenset({"C02"}), 0.5, 0.5, 1.5, 0.0, 1.0],
        ],
        columns=["antecedents", "consequents", "support", "confidence", "lift",
                 "leverage", "conviction"],
    )


def test_build_rule_index_filters_and_deduplicates():
    index = hyb.build_rule_index(_rules_df(), max_antecedent_size=2)
    # 3-item antecedent dropped.
    assert not any(len(k) > 2 for k in index)
    # {C01} -> C02 keeps the STRONGER rule (0.8 conf) not the 0.5 one.
    strong = hyb._rule_score(0.8, 3.0, 0.5)
    weak = hyb._rule_score(0.5, 1.5, 0.5)
    assert index[frozenset({"C01"})]["C02"] == pytest.approx(strong)
    assert strong > weak


def test_association_scores_for_student_subset_lookup():
    index = hyb.build_rule_index(_rules_df(), max_antecedent_size=2)
    scores = hyb.association_scores_for_student({"C01", "C02"}, index, max_antecedent_size=2)
    # {C01} rules + {C01,C02} rule all apply.
    assert "C02" in scores and "C04" in scores
    # A student missing C02 only gets the {C01} rules.
    scores_partial = hyb.association_scores_for_student({"C01"}, index, max_antecedent_size=2)
    assert "C04" not in scores_partial
    assert "C02" in scores_partial
    # Empty passed set -> no applicable rules.
    assert hyb.association_scores_for_student(set(), index) == {}


# ---------------------------------------------------------------------------
# End-to-end on tiny frames
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_frames():
    students = pd.DataFrame(
        [
            ["ST1", "Alice", "Data Science", "Year 3", "Data Science"],
            ["ST2", "Bob", "Cyber Security", "Year 1", "Cyber Security"],
        ],
        columns=["student_id", "name", "major", "academic_level", "interests"],
    )
    courses = pd.DataFrame(
        [
            ["C01", "Intro", "Programming", "Beginner", "", "x"],
            ["C02", "Python", "Programming", "Beginner", "C01", "x"],
            ["C03", "Stats", "Mathematics", "Beginner", "C01", "x"],
            ["C04", "ML", "Artificial Intelligence", "Advanced", f"C02{SEP}C03", "x"],
            ["C05", "Marketing", "Business", "Beginner", "", "x"],
        ],
        columns=["course_id", "course_name", "category", "difficulty",
                 "prerequisites", "skills"],
    )
    enrollments = pd.DataFrame(
        [
            ["E1", "ST1", "C01", "A", 1, "2025-09-01"],
            ["E2", "ST1", "C02", "B", 1, "2025-10-01"],
        ],
        columns=["enrollment_id", "student_id", "course_id", "grade",
                 "completed", "enrollment_date"],
    )
    activity = pd.DataFrame(
        [
            ["ST1", "C01", 10.0, 5, 90.0],
            ["ST1", "C02", 20.0, 8, 80.0],
        ],
        columns=["student_id", "course_id", "time_spent", "lectures_watched",
                 "engagement_score"],
    )
    return {"students": students, "courses": courses,
            "enrollments": enrollments, "activity": activity}


def test_run_hybrid_on_tiny_frames(tiny_frames):
    result = hyb.run_hybrid_recommender(tiny_frames)
    recs = result["recommendations"]
    assert list(recs.columns) == ["student_id", *hyb.RECOMMENDATION_COLUMNS]

    st1 = recs[recs["student_id"] == "ST1"]
    # ST1 passed C01,C02 -> legal candidates C03 (needs C01) and C05.
    assert set(st1["course_id"]) <= {"C03", "C05"}
    assert not st1.empty

    st2 = recs[recs["student_id"] == "ST2"]
    # ST2 cold start: only prerequisite-free C01, C05 are legal.
    assert set(st2["course_id"]) <= {"C01", "C05"}
    assert not st2.empty  # profile matching carries the cold start


def test_hybrid_cold_start_has_no_cf_but_profile(tiny_frames):
    result = hyb.run_hybrid_recommender(tiny_frames, student_ids=["ST2"])
    recs = result["recommendations"]
    assert (recs["cf_score"] == 0).all()
    assert (recs["profile_score"] > 0).any()


def test_miner_parity_proves_single_association_signal(tiny_frames):
    """Apriori and FP-Growth must yield identical hybrid output — mining is
    one signal, not two independent votes."""
    via_apriori = hyb.run_hybrid_recommender(tiny_frames, miner="apriori")
    via_fpgrowth = hyb.run_hybrid_recommender(tiny_frames, miner="fp_growth")
    pd.testing.assert_frame_equal(
        via_apriori["recommendations"], via_fpgrowth["recommendations"]
    )
    # Exactly three hybrid components exist — no double-counted miner.
    assert set(config.HYBRID_WEIGHTS) == {
        "collaborative_filtering",
        "association_rules",
        "profile_matching",
    }


def test_invalid_inputs(tiny_frames):
    with pytest.raises(ValueError):
        hyb.recommend_for_student("ST999", tiny_frames)
    with pytest.raises(ValueError):
        hyb.run_hybrid_recommender(tiny_frames, student_ids=["ST999"])
    with pytest.raises(ValueError):
        hyb.run_hybrid_recommender(tiny_frames, miner="not_a_miner")


def test_recommend_for_student_matches_batch(tiny_frames):
    single = hyb.recommend_for_student("ST1", tiny_frames)
    batch = hyb.run_hybrid_recommender(tiny_frames, student_ids=["ST1"])
    batch_st1 = batch["recommendations"].drop(columns=["student_id"])
    pd.testing.assert_frame_equal(single.reset_index(drop=True), batch_st1.reset_index(drop=True))


def test_deterministic_output(tiny_frames):
    first = hyb.run_hybrid_recommender(tiny_frames)
    second = hyb.run_hybrid_recommender(tiny_frames)
    pd.testing.assert_frame_equal(first["recommendations"], second["recommendations"])


# ---------------------------------------------------------------------------
# Integration on the real dataset
# ---------------------------------------------------------------------------


def test_hybrid_on_generated_dataset(dataset):
    # Subset keeps runtime reasonable; legality is checked per row.
    sample_ids = list(dataset["students"]["student_id"].head(40))
    result = hyb.run_hybrid_recommender(dataset, student_ids=sample_ids)
    recs = result["recommendations"]
    assert not recs.empty
    assert list(recs.columns) == ["student_id", *hyb.RECOMMENDATION_COLUMNS]
    assert recs["final_score"].between(0, 100).all()
    assert (recs["rank"] >= 1).all()

    from preprocessing import preprocess
    from utils.helpers import build_prerequisite_map

    histories = preprocess.build_course_histories(dataset["enrollments"])
    prereq_map = build_prerequisite_map(dataset["courses"])
    for row in recs.itertuples(index=False):
        history = histories[row.student_id]
        assert row.course_id not in history["attempted"]
        assert prereq_map[row.course_id] <= history["passed"]

    # Association component is a single mined source.
    assert result["association"]["miner"] == config.HYBRID_RULE_MINER
