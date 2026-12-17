"""Tests for the Student Dashboard service functions.

academic_progress and student_activity accept optional frame arguments,
so edge cases are tested on tiny synthetic frames — the real dataset
is only read, never modified.
"""

import pandas as pd
import pytest

import config
from services import recommendation_service as svc


# ---------------------------------------------------------------------------
# academic_progress — real data correctness
# ---------------------------------------------------------------------------


def test_academic_progress_matches_manual_computation():
    frames = svc.load_frames()
    enrollments = frames["enrollments"]
    sid = "S001"
    sub = enrollments[enrollments["student_id"] == sid]
    finished = sub[sub["completed"] == 1]
    passed = finished[finished["grade"].isin(config.PASSING_GRADES)]

    p = svc.academic_progress(sid)
    assert p["attempted"] == len(sub)
    assert p["finished"] == len(finished)
    assert p["passed"] == len(passed)
    assert p["failed"] == len(finished) - len(passed)
    assert p["in_progress"] == int((sub["completed"] == 0).sum())
    assert p["completion_rate"] == pytest.approx(
        len(finished) / len(sub) if len(sub) else 0.0
    )
    assert p["pass_rate"] == pytest.approx(
        len(passed) / len(finished) if len(finished) else 0.0
    )


# ---------------------------------------------------------------------------
# academic_progress — edge cases on tiny frames
# ---------------------------------------------------------------------------


def _tiny_enrollments(rows):
    return pd.DataFrame(
        rows,
        columns=["enrollment_id", "student_id", "course_id", "grade",
                 "completed", "enrollment_date"],
    )


def test_progress_empty_history():
    p = svc.academic_progress(
        "SNEW", enrollments=_tiny_enrollments([])
    )
    assert p["attempted"] == 0 and p["finished"] == 0
    assert p["completion_rate"] == 0.0 and p["pass_rate"] == 0.0
    assert p["avg_grade_points"] is None


def test_progress_only_in_progress():
    enr = _tiny_enrollments(
        [("E1", "S1", "C01", "", 0, "2025-01-01"),
         ("E2", "S1", "C02", "", 0, "2025-01-02")]
    )
    p = svc.academic_progress("S1", enrollments=enr)
    assert p["attempted"] == 2 and p["finished"] == 0
    assert p["in_progress"] == 2
    assert p["completion_rate"] == 0.0


def test_progress_mixed_outcomes():
    enr = _tiny_enrollments(
        [("E1", "S1", "C01", "A", 1, "2025-01-01"),
         ("E2", "S1", "C02", "F", 1, "2025-01-02"),
         ("E3", "S1", "C03", "C", 1, "2025-01-03"),
         ("E4", "S1", "C04", "", 0, "2025-01-04")]
    )
    p = svc.academic_progress("S1", enrollments=enr)
    assert p["finished"] == 3 and p["passed"] == 2 and p["failed"] == 1
    assert p["in_progress"] == 1
    # A=4, F=0, C=2 → mean 2.0
    assert p["avg_grade_points"] == pytest.approx(2.0)
    assert p["pass_rate"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# student_activity
# ---------------------------------------------------------------------------


def _tiny_activity(rows):
    return pd.DataFrame(
        rows,
        columns=["activity_id", "student_id", "course_id", "time_spent",
                 "lectures_watched", "engagement_score"],
    )


def _tiny_courses():
    return pd.DataFrame(
        {"course_id": ["C01", "C02"], "course_name": ["Alpha", "Beta"],
         "category": ["Programming", "Databases"]}
    )


def _tiny_enrollments_for_activity():
    return _tiny_enrollments(
        [("E1", "S1", "C01", "A", 1, "2025-01-01"),
         ("E2", "S1", "C02", "B", 1, "2025-02-01")]
    )


def test_activity_empty_returns_typed_frame():
    out = svc.student_activity(
        "S1",
        activity=_tiny_activity([]),
        courses=_tiny_courses(),
        enrollments=_tiny_enrollments_for_activity(),
    )
    assert out.empty
    assert "engagement_score" in out.columns


def test_activity_sorted_by_enrollment_date_desc():
    act = _tiny_activity(
        [("A1", "S1", "C01", 10.0, 2, 50.0),
         ("A2", "S1", "C02", 20.0, 4, 90.0)]
    )
    out = svc.student_activity(
        "S1", activity=act, courses=_tiny_courses(),
        enrollments=_tiny_enrollments_for_activity(),
    )
    assert len(out) == 2
    # C02 enrolled later → first row
    assert out.iloc[0]["course_id"] == "C02"
    assert out.iloc[0]["course_name"] == "Beta"
    assert out.iloc[0]["engagement_score"] == 90.0
    assert out.iloc[1]["enrollment_date"].strftime("%Y-%m-%d") == "2025-01-01"


def test_activity_missing_course_metadata_is_graceful():
    act = _tiny_activity(
        [("A1", "S1", "C99", 10.0, 2, 50.0)]  # C99 not in catalog
    )
    out = svc.student_activity(
        "S1", activity=act, courses=_tiny_courses(),
        enrollments=_tiny_enrollments_for_activity(),
    )
    assert len(out) == 1
    assert pd.isna(out.iloc[0]["course_name"])
    assert pd.isna(out.iloc[0]["enrollment_date"])


def test_activity_missing_values_kept_not_dropped():
    """NaN engagement must survive the merge (display layer handles it)."""
    act = _tiny_activity(
        [("A1", "S1", "C01", 10.0, 2, "")]
    )
    act["engagement_score"] = pd.to_numeric(act["engagement_score"], errors="coerce")
    out = svc.student_activity(
        "S1", activity=act, courses=_tiny_courses(),
        enrollments=_tiny_enrollments_for_activity(),
    )
    assert len(out) == 1
    assert pd.isna(out.iloc[0]["engagement_score"])


# ---------------------------------------------------------------------------
# Real-data integration
# ---------------------------------------------------------------------------


def test_activity_real_student_consistent_with_dataset():
    frames = svc.load_frames()
    sid = "S001"
    out = svc.student_activity(sid)
    expected = len(
        frames["activity"][frames["activity"]["student_id"] == sid]
    )
    assert len(out) == expected
    # every row has resolvable course name
    assert out["course_name"].notna().all()
    # sorted descending by enrollment date
    dates = pd.to_datetime(out["enrollment_date"])
    assert dates.is_monotonic_decreasing


def test_dashboard_metrics_consistent_with_summary():
    """The page's KPI sources must agree: summary vs progress."""
    s = svc.student_summary("S001")
    p = svc.academic_progress("S001")
    assert s["n_finished"] == p["finished"]
    assert s["n_in_progress"] == p["in_progress"]
    assert s["n_recommendations"] >= 0


def test_recommendations_available_for_dashboard_student():
    recs = svc.hybrid_recommendations("S001")
    assert not recs.empty
    assert {"final_score", "rank", "contributing_algorithms",
            "explanation"} <= set(recs.columns)
