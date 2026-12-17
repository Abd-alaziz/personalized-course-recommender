"""Tests for student creation: validation, atomic CSV persistence,
cache invalidation, and end-to-end recommendations for new students.

All writes happen in tmp_path copies of the real CSVs — the project
dataset is never touched.
"""

import shutil
from pathlib import Path

import pandas as pd
import pytest

import config
from algorithms import hybrid_recommender
from data_generation.generate_dataset import load_generated_dataset
from services import recommendation_service as svc
from services import student_service as stud
from utils import helpers


@pytest.fixture()
def data_dir(tmp_path) -> Path:
    """A writable copy of the real dataset CSVs."""
    for name in ("students.csv", "courses.csv", "enrollments.csv",
                 "learning_activity.csv"):
        shutil.copy(config.DATA_DIR / name, tmp_path / name)
    return tmp_path


def _valid_kwargs(**overrides):
    base = dict(
        student_id="S999",
        name="Test Student",
        major="Computer Science",
        academic_level="Year 2",
        interests=["Artificial Intelligence", "Software Engineering"],
        completed_courses=[
            {"course_id": "C01", "grade": "A", "engagement_score": 80.0,
             "time_spent": 40.0, "lectures_watched": 12},
            {"course_id": "C02", "grade": "B"},
        ],
        in_progress_courses=["C03"],
    )
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_next_student_id():
    assert stud.next_student_id(["S001", "S400", "S042"]) == "S401"
    assert stud.next_student_id([]) == "S001"
    assert stud.next_student_id(["X9", "S7"]) == "S008"


def test_validate_accepts_valid_record(data_dir):
    courses = pd.read_csv(data_dir / "courses.csv", dtype=str)
    students = pd.read_csv(data_dir / "students.csv", dtype=str)
    errors, warnings = stud.validate_new_student(
        **_valid_kwargs(),
        courses=courses,
        existing_student_ids=students["student_id"].tolist(),
    )
    assert errors == []
    # C02 may legitimately warn if its prereqs aren't in the claimed set —
    # warnings are advisory, not errors.
    assert isinstance(warnings, list)


def test_validate_rejects_duplicate_id(data_dir):
    courses = pd.read_csv(data_dir / "courses.csv", dtype=str)
    students = pd.read_csv(data_dir / "students.csv", dtype=str)
    errors, _ = stud.validate_new_student(
        **_valid_kwargs(student_id="S001"),
        courses=courses,
        existing_student_ids=students["student_id"].tolist(),
    )
    assert any("already exists" in e for e in errors)


def test_validate_rejects_bad_fields(data_dir):
    courses = pd.read_csv(data_dir / "courses.csv", dtype=str)
    students = pd.read_csv(data_dir / "students.csv", dtype=str)
    errors, _ = stud.validate_new_student(
        **_valid_kwargs(
            student_id="bad id!", name="", major="Underwater Basket Weaving",
            academic_level="Year 9", interests=["Knitting"],
        ),
        courses=courses,
        existing_student_ids=students["student_id"].tolist(),
    )
    joined = " ".join(errors)
    assert "invalid" in joined and "Name" in joined
    assert "Major" in joined and "Academic level" in joined
    assert "interest" in joined.lower()


def test_validate_rejects_bad_grade_and_course(data_dir):
    courses = pd.read_csv(data_dir / "courses.csv", dtype=str)
    students = pd.read_csv(data_dir / "students.csv", dtype=str)
    errors, _ = stud.validate_new_student(
        **_valid_kwargs(
            completed_courses=[{"course_id": "C01", "grade": "Z"},
                               {"course_id": "C99", "grade": "A"}],
        ),
        courses=courses,
        existing_student_ids=students["student_id"].tolist(),
    )
    joined = " ".join(errors)
    assert "grade" in joined and "C99" in joined


def test_validate_rejects_duplicate_course_selection(data_dir):
    courses = pd.read_csv(data_dir / "courses.csv", dtype=str)
    students = pd.read_csv(data_dir / "students.csv", dtype=str)
    errors, _ = stud.validate_new_student(
        **_valid_kwargs(
            completed_courses=[{"course_id": "C01", "grade": "A"}],
            in_progress_courses=["C01"],
        ),
        courses=courses,
        existing_student_ids=students["student_id"].tolist(),
    )
    assert any("Duplicate" in e for e in errors)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _read(data_dir, name):
    return pd.read_csv(data_dir / name, dtype=str, keep_default_na=False)


def test_create_student_appends_all_csvs(data_dir):
    before = {n: len(_read(data_dir, n)) for n in
              ("students.csv", "enrollments.csv", "learning_activity.csv")}
    result = stud.create_student(data_dir=data_dir, **_valid_kwargs())

    students = _read(data_dir, "students.csv")
    assert len(students) == before["students.csv"] + 1
    row = students.iloc[-1]
    assert row["student_id"] == "S999"
    assert row["major"] == "Computer Science"
    assert "Artificial Intelligence" in row["interests"]

    enrollments = _read(data_dir, "enrollments.csv")
    assert len(enrollments) == before["enrollments.csv"] + 3  # 2 done + 1 progress
    new = enrollments[enrollments["student_id"] == "S999"]
    assert set(new["completed"]) == {"1", "1", "0"}
    assert (new[new["completed"] == "1"]["grade"] == "A").any()
    assert (new[new["completed"] == "0"]["grade"] == "").all()

    activity = _read(data_dir, "learning_activity.csv")
    # activity only for completed courses — no fabricated telemetry for
    # in-progress enrollments
    assert len(activity) == before["learning_activity.csv"] + 2
    new_act = activity[activity["student_id"] == "S999"]
    assert set(new_act["course_id"]) == {"C01", "C02"}
    assert result["enrollments_added"] == 3
    assert result["activity_added"] == 2


def test_create_student_preserves_existing_rows(data_dir):
    """Original rows must be untouched — only appended."""
    orig_students = _read(data_dir, "students.csv")
    orig_enrollments = _read(data_dir, "enrollments.csv")
    stud.create_student(data_dir=data_dir, **_valid_kwargs())
    new_students = _read(data_dir, "students.csv")
    new_enrollments = _read(data_dir, "enrollments.csv")
    pd.testing.assert_frame_equal(orig_students, new_students.iloc[:-1])
    pd.testing.assert_frame_equal(orig_enrollments, new_enrollments.iloc[:-3])


def test_create_student_rejects_duplicate_without_writing(data_dir):
    before = _read(data_dir, "students.csv")
    with pytest.raises(ValueError, match="already exists"):
        stud.create_student(
            data_dir=data_dir, **_valid_kwargs(student_id="S001")
        )
    pd.testing.assert_frame_equal(before, _read(data_dir, "students.csv"))


def test_failed_write_restores_all_files(data_dir, monkeypatch):
    """If the second file write fails, the first file's new rows are rolled back."""
    orig = {n: (data_dir / n).read_bytes() for n in
            ("students.csv", "enrollments.csv", "learning_activity.csv")}
    calls = {"n": 0}
    real_write = stud._write_csv_atomic

    def flaky(path, df):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk failure")
        return real_write(path, df)

    monkeypatch.setattr(stud, "_write_csv_atomic", flaky)
    with pytest.raises(OSError):
        stud.create_student(data_dir=data_dir, **_valid_kwargs())
    for name, blob in orig.items():
        assert (data_dir / name).read_bytes() == blob, f"{name} not restored"


def test_ids_are_sequential(data_dir):
    stud.create_student(data_dir=data_dir, **_valid_kwargs())
    stud.create_student(
        data_dir=data_dir,
        **_valid_kwargs(student_id="S1000", name="Second Student",
                        completed_courses=[], in_progress_courses=[]),
    )
    enrollments = _read(data_dir, "enrollments.csv")
    new = enrollments[enrollments["student_id"].isin(["S999", "S1000"])]
    assert new["enrollment_id"].is_unique
    assert new["enrollment_id"].str.match(r"E\d{5}").all()


# ---------------------------------------------------------------------------
# End-to-end recommendations on the augmented dataset
# ---------------------------------------------------------------------------


def test_new_student_gets_legal_recommendations(data_dir):
    stud.create_student(data_dir=data_dir, **_valid_kwargs())
    frames = load_generated_dataset(data_dir)
    prereq_map = helpers.build_prerequisite_map(frames["courses"])
    histories = __import__("preprocessing.preprocess", fromlist=["x"]) \
        .build_course_histories(frames["enrollments"])

    recs = hybrid_recommender.recommend_for_student("S999", frames)
    history = histories["S999"]
    valid = set(frames["courses"]["course_id"])
    for cid in recs["course_id"]:
        assert cid in valid
        assert cid not in history["attempted"]
        assert not helpers.unmet_prerequisites(cid, prereq_map, history["passed"])
    # C01, C02 attempted; C03 in progress — none may appear
    assert not {"C01", "C02", "C03"} & set(recs["course_id"])


def test_cold_start_student_gets_profile_recommendations(data_dir):
    """New student with zero courses → profile matching still recommends."""
    stud.create_student(
        data_dir=data_dir,
        **_valid_kwargs(student_id="S998", name="Freshman",
                        completed_courses=[], in_progress_courses=[]),
    )
    frames = load_generated_dataset(data_dir)
    recs = hybrid_recommender.recommend_for_student("S998", frames)
    assert not recs.empty
    assert "profile_matching" in set(
        "|".join(recs["contributing_algorithms"]).split("|")
    ) or (recs["profile_score"] > 0).any()


def test_student_with_all_courses_attempted_gets_empty(data_dir):
    """Claiming every catalog course → zero legal candidates, no crash."""
    courses = pd.read_csv(data_dir / "courses.csv", dtype=str)
    all_completed = [
        {"course_id": cid, "grade": "C"} for cid in courses["course_id"]
    ]
    stud.create_student(
        data_dir=data_dir,
        **_valid_kwargs(student_id="S997", name="Completionist",
                        completed_courses=all_completed,
                        in_progress_courses=[]),
    )
    frames = load_generated_dataset(data_dir)
    recs = hybrid_recommender.recommend_for_student("S997", frames)
    assert recs.empty


def test_existing_students_unaffected_in_tmp_dataset(data_dir):
    """Appending a student must not alter existing students' rows."""
    stud.create_student(data_dir=data_dir, **_valid_kwargs())
    frames = load_generated_dataset(data_dir)
    orig = load_generated_dataset(config.DATA_DIR)
    for table in ("students", "courses", "enrollments", "activity"):
        old = orig[table]
        new = frames[table]
        # every original row still present, unchanged
        merged = new.merge(old, how="inner", suffixes=("", "_orig"))
        assert len(merged) == len(old)


# ---------------------------------------------------------------------------
# Cache invalidation
# ---------------------------------------------------------------------------


def test_refresh_all_caches_rebuilds_cleanly():
    """refresh_all_caches must clear every cached function without error
    and cached values must be identical afterwards (dataset unchanged)."""
    before_students = svc.student_ids()
    before_recs = svc.hybrid_recommendations("S001")
    svc.refresh_all_caches()
    assert svc.student_ids() == before_students
    after_recs = svc.hybrid_recommendations("S001")
    pd.testing.assert_frame_equal(
        before_recs[["course_id", "final_score", "rank"]],
        after_recs[["course_id", "final_score", "rank"]],
    )
    # bundle rebuilt: new object with same shapes
    bundle = svc.engine_bundle()
    assert bundle["grade_matrix"].shape[0] == len(svc.student_ids())
