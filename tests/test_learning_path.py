"""Tests for services/learning_path_service.py.

Synthetic tests drive _plan_path with a stub stage scorer so
prerequisite ordering, cycles, invalid references, and edge cases are
verified deterministically. Integration tests run the real engine on
the actual dataset (read-only — CSVs are never modified).
"""

import pandas as pd
import pytest

from services import learning_path_service as lp
from services import recommendation_service as svc
from utils import helpers


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _courses(rows):
    """rows: list of (course_id, name, prereq_ids)."""
    return pd.DataFrame(
        [
            {
                "course_id": cid,
                "course_name": name,
                "category": "Cat",
                "difficulty": "Beginner",
                "prerequisites": ";".join(prereqs),
            }
            for cid, name, prereqs in rows
        ]
    )


def _prereq_map(courses):
    return helpers.build_prerequisite_map(courses)


def _stub_scorer(scores):
    """score_stage(satisfied, legal) -> fused-style frame, score desc."""
    def score(satisfied, legal):
        rows = [
            {
                "course_id": cid,
                "final_score": scores.get(cid, 50.0),
                "rank": i + 1,
                "contributing_algorithms": "profile_matching",
            }
            for i, cid in enumerate(
                sorted(legal, key=lambda c: (-scores.get(c, 50.0), c))
            )
        ]
        return pd.DataFrame(rows)
    return score


def _history(passed=(), attempted=()):
    attempted = set(attempted) | set(passed)
    return {"attempted": attempted, "passed": set(passed), "finished": set(passed)}


def _plan(courses, history, scores=None):
    return lp._plan_path(
        "S999",
        courses,
        _prereq_map(courses),
        history,
        _stub_scorer(scores or {}),
    )


CHAIN = _courses([
    ("C1", "Course One", []),
    ("C2", "Course Two", ["C1"]),
    ("C3", "Course Three", ["C2"]),
])


# ---------------------------------------------------------------------------
# Prerequisite ordering (synthetic)
# ---------------------------------------------------------------------------


def test_prerequisite_chain_orders_stages():
    plan = _plan(CHAIN, _history(), scores={"C1": 1, "C2": 100, "C3": 90})
    order = [e["course_id"] for e in plan["path"]]
    # C2 outscores C1 but cannot precede it.
    assert order == ["C1", "C2", "C3"]
    stages = [e["stage"] for e in plan["path"]]
    assert stages == [1, 2, 3]


def test_multiple_prerequisites_all_required():
    courses = _courses([
        ("A", "A", []),
        ("B", "B", []),
        ("C", "C", ["A", "B"]),
    ])
    plan = _plan(courses, _history(), scores={"C": 100, "A": 1, "B": 2})
    order = [e["course_id"] for e in plan["path"]]
    assert order.index("C") > order.index("A")
    assert order.index("C") > order.index("B")
    entry_c = plan["path"][-1]
    assert {p["course_id"] for p in entry_c["prerequisites"]} == {"A", "B"}
    assert len(entry_c["scheduled_prerequisite_positions"]) == 2


def test_passed_prerequisite_satisfies_immediately():
    plan = _plan(CHAIN, _history(passed=["C1", "C2"]))
    # C3 is legal at stage 1 — no extra stage needed.
    assert [e["course_id"] for e in plan["path"]] == ["C3"]
    assert plan["path"][0]["stage"] == 1
    assert plan["path"][0]["prerequisites"][0]["status"] == "passed"


def test_in_progress_prerequisite_blocks_forever():
    # C1 attempted but not passed (in progress) -> C2, C3 unreachable.
    plan = _plan(CHAIN, _history(attempted=["C1"]))
    assert plan["path"] == []
    reasons = {u["course_id"]: u["block_reason"] for u in plan["unavailable"]}
    assert reasons["C2"] == lp.BLOCK_UNPASSED_PREREQUISITE
    assert reasons["C3"] == lp.BLOCK_DEPENDENT


def test_failed_prerequisite_blocks():
    plan = _plan(CHAIN, _history(attempted=["C1"]))  # attempted, not passed == failed/in-progress
    assert all(e["course_id"] != "C2" for e in plan["path"])


def test_attempted_courses_never_scheduled():
    plan = _plan(CHAIN, _history(attempted=["C2"]))
    ids = [e["course_id"] for e in plan["path"]]
    assert "C2" not in ids
    # C1 still schedulable; C3 blocked by unpassed C2.
    assert ids == ["C1"]


def test_prerequisite_cycle_detected():
    courses = _courses([
        ("A", "A", ["B"]),
        ("B", "B", ["A"]),
        ("C", "C", ["A"]),
        ("D", "D", []),
    ])
    plan = _plan(courses, _history())
    reasons = {u["course_id"]: u["block_reason"] for u in plan["unavailable"]}
    assert reasons["A"] == lp.BLOCK_CYCLE
    assert reasons["B"] == lp.BLOCK_CYCLE
    assert reasons["C"] == lp.BLOCK_DEPENDENT
    assert [e["course_id"] for e in plan["path"]] == ["D"]


def test_invalid_prerequisite_reference():
    courses = _courses([
        ("A", "A", ["C99"]),  # C99 not in catalog
        ("B", "B", []),
    ])
    plan = _plan(courses, _history())
    reasons = {u["course_id"]: u["block_reason"] for u in plan["unavailable"]}
    assert reasons["A"] == lp.BLOCK_INVALID_REFERENCE
    u = next(u for u in plan["unavailable"] if u["course_id"] == "A")
    assert u["unmet_prerequisites"][0]["in_catalog"] is False


def test_self_prerequisite_is_cycle():
    courses = _courses([("A", "A", ["A"]), ("B", "B", [])])
    plan = _plan(courses, _history())
    reasons = {u["course_id"]: u["block_reason"] for u in plan["unavailable"]}
    assert reasons["A"] == lp.BLOCK_CYCLE


# ---------------------------------------------------------------------------
# Edge cases (synthetic)
# ---------------------------------------------------------------------------


def test_empty_when_all_attempted():
    plan = _plan(CHAIN, _history(attempted=["C1", "C2", "C3"]))
    assert plan["status"] == "empty"
    assert "already been attempted" in plan["status_reason"]
    assert plan["path"] == []


def test_cold_start_empty_history():
    plan = _plan(CHAIN, _history())
    # Only C1 is legal at stage 1 for a cold-start student.
    assert plan["path"][0]["course_id"] == "C1"
    assert plan["path"][0]["stage"] == 1
    assert plan["stats"]["n_passed"] == 0


def test_score_ordering_within_stage():
    courses = _courses([
        ("A", "A", []), ("B", "B", []), ("C", "C", []),
    ])
    plan = _plan(courses, _history(), scores={"A": 10, "B": 90, "C": 50})
    assert [e["course_id"] for e in plan["path"]] == ["B", "C", "A"]
    assert all(e["stage"] == 1 for e in plan["path"])


def test_no_duplicate_courses():
    plan = _plan(CHAIN, _history(), scores={"C1": 5, "C2": 5, "C3": 5})
    ids = [e["course_id"] for e in plan["path"]]
    assert len(ids) == len(set(ids))


def test_deterministic_output():
    p1 = _plan(CHAIN, _history(), scores={"C1": 1, "C2": 2, "C3": 3})
    p2 = _plan(CHAIN, _history(), scores={"C1": 1, "C2": 2, "C3": 3})
    assert p1 == p2


def test_unavailable_block_reasons_are_known():
    plan = _plan(CHAIN, _history(attempted=["C1"]))
    for u in plan["unavailable"]:
        assert u["block_reason"] in lp.BLOCK_REASONS
        assert u["block_reason_label"]


# ---------------------------------------------------------------------------
# Real-data integration (read-only)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_plan():
    return lp.generate_learning_path("S001")


def test_real_path_nonempty(real_plan):
    assert real_plan["status"] == "ok"
    assert real_plan["stats"]["n_path"] > 0


def test_real_stage1_matches_hybrid_output(real_plan):
    """Stage-1 path entries must equal hybrid_recommendations exactly."""
    hybrid = svc.hybrid_recommendations("S001")
    stage1 = [e for e in real_plan["path"] if e["stage"] == 1]
    assert [e["course_id"] for e in stage1] == list(hybrid["course_id"])
    scores = {e["course_id"]: e["final_score"] for e in stage1}
    for _, row in hybrid.iterrows():
        assert scores[row["course_id"]] == pytest.approx(row["final_score"])


def test_real_prerequisite_ordering_invariant(real_plan):
    bundle = svc.engine_bundle()
    prereq_map = bundle["prerequisite_map"]
    history = bundle["histories"]["S001"]
    pos = {e["course_id"]: e["position"] for e in real_plan["path"]}
    for e in real_plan["path"]:
        for pid in prereq_map.get(e["course_id"], frozenset()):
            if pid in history["passed"]:
                continue  # already completed — fine anywhere
            assert pid in pos, f"{e['course_id']} requires unscheduled {pid}"
            assert pos[pid] < e["position"], (
                f"{e['course_id']} (#{e['position']}) before prereq {pid} "
                f"(#{pos[pid]})"
            )


def test_real_path_courses_unattempted(real_plan):
    history = svc.engine_bundle()["histories"]["S001"]
    for e in real_plan["path"]:
        assert e["course_id"] not in history["attempted"]


def test_real_no_duplicates(real_plan):
    ids = [e["course_id"] for e in real_plan["path"]]
    assert len(ids) == len(set(ids))


def test_real_deterministic(real_plan):
    again = lp.generate_learning_path("S001")
    assert again == real_plan


def test_real_in_progress_not_in_path(real_plan):
    in_progress_ids = {r["course_id"] for r in real_plan["in_progress"]}
    path_ids = {e["course_id"] for e in real_plan["path"]}
    assert in_progress_ids.isdisjoint(path_ids)


def test_real_unavailable_have_reasons(real_plan):
    for u in real_plan["unavailable"]:
        assert u["block_reason"] in lp.BLOCK_REASONS
        assert u["unmet_prerequisites"]


def test_real_dataset_unmodified():
    """Path generation is read-only: CSV row counts are unchanged."""
    before = {
        name: len(df) for name, df in svc.load_frames().items()
    }
    lp.generate_learning_path("S002")
    lp.generate_learning_path("S003")
    after = {name: len(df) for name, df in svc.load_frames().items()}
    assert before == after


def test_unknown_student_raises():
    with pytest.raises(ValueError, match="Unknown student_id"):
        lp.generate_learning_path("S9999")
