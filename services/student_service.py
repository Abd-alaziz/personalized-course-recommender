"""
Student creation service: validation + atomic CSV persistence.

Extends the CSV-based architecture — no database. All writes go through
create_student(), which:

1. Validates the whole record BEFORE touching any file.
2. Reads the three CSVs, appends rows in memory.
3. Writes each file to a temp path, then os.replace()s — with byte-level
   backups restored if any step fails, so a failed save never leaves
   partially updated CSVs.

After a successful write the caller should invoke
recommendation_service.refresh_all_caches() so the engine rebuilds with
the new student (new transactions, grade matrix row, similarity column).
"""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

import config
from data_generation.catalog import INTERESTS, MAJOR_PRIMARY_INTERESTS, MAJORS
from utils import helpers

STUDENT_CSV = "students.csv"
ENROLLMENTS_CSV = "enrollments.csv"
ACTIVITY_CSV = "learning_activity.csv"

STUDENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,19}$")
VALID_LEVELS = ("Year 1", "Year 2", "Year 3", "Year 4")
VALID_GRADES = tuple(config.CF_GRADE_SCALE)  # A B C D F

# Reasonable bounds for activity fields (match generator's observed range).
ENGAGEMENT_MIN, ENGAGEMENT_MAX = 0.0, 100.0
TIME_SPENT_MIN, TIME_SPENT_MAX = 0.0, 600.0
LECTURES_MIN, LECTURES_MAX = 0, 50


def next_student_id(existing_ids: list[str] | pd.Index) -> str:
    """Suggest the next sequential ID: S401 after S400, S001 when empty."""
    highest = 0
    for sid in existing_ids:
        match = re.fullmatch(r"S(\d+)", str(sid).strip(), flags=re.IGNORECASE)
        if match:
            highest = max(highest, int(match.group(1)))
    return f"S{highest + 1:03d}"


def _read_csv(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / name, dtype=str, keep_default_na=False)


def _next_enrollment_id(enrollments: pd.DataFrame) -> int:
    if enrollments.empty or "enrollment_id" not in enrollments:
        return 1
    nums = pd.to_numeric(
        enrollments["enrollment_id"].astype(str).str.extract(r"(\d+)", expand=False),
        errors="coerce",
    ).dropna()
    return int(nums.max()) + 1 if len(nums) else 1


def _next_activity_id(activity: pd.DataFrame) -> int:
    if activity.empty or "activity_id" not in activity:
        return 1
    nums = pd.to_numeric(
        activity["activity_id"].astype(str).str.extract(r"(\d+)", expand=False),
        errors="coerce",
    ).dropna()
    return int(nums.max()) + 1 if len(nums) else 1


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_new_student(
    *,
    student_id: str,
    name: str,
    major: str,
    academic_level: str,
    interests: list[str],
    completed_courses: list[dict[str, Any]],
    in_progress_courses: list[str],
    courses: pd.DataFrame,
    existing_student_ids: set[str] | list[str] | pd.Index,
) -> tuple[list[str], list[str]]:
    """Validate a new-student record.

    Returns (errors, warnings). Errors block creation; warnings are
    advisory (e.g. claimed history that skips prerequisites — allowed as
    transfer credit, but surfaced to the user).
    """
    errors: list[str] = []
    warnings: list[str] = []
    existing = {str(s) for s in existing_student_ids}
    valid_courses = set(courses["course_id"].astype(str))
    course_names = dict(zip(courses["course_id"].astype(str), courses["course_name"]))
    prereq_map = helpers.build_prerequisite_map(courses)

    # --- identity ---------------------------------------------------------
    sid = (student_id or "").strip()
    if not sid:
        errors.append("Student ID is required.")
    elif not STUDENT_ID_PATTERN.match(sid):
        errors.append(
            f"Student ID {sid!r} is invalid — use letters, digits, '-' or '_'."
        )
    elif sid in existing:
        errors.append(f"Student ID {sid!r} already exists.")

    if not (name or "").strip():
        errors.append("Name is required.")

    if major not in MAJORS:
        errors.append(f"Major must be one of: {', '.join(MAJORS)}.")

    if academic_level not in VALID_LEVELS:
        errors.append(f"Academic level must be one of: {', '.join(VALID_LEVELS)}.")

    interests = [i for i in (interests or []) if str(i).strip()]
    if not interests:
        errors.append("Select at least one interest.")
    bad_interests = [i for i in interests if i not in INTERESTS]
    if bad_interests:
        errors.append(f"Unknown interests: {bad_interests}.")

    # --- course selections --------------------------------------------------
    completed_ids = [str(c.get("course_id", "")).strip() for c in completed_courses]
    in_progress_ids = [str(c).strip() for c in in_progress_courses]

    for cid in completed_ids + in_progress_ids:
        if cid not in valid_courses:
            errors.append(f"Unknown course_id: {cid!r}.")

    dupes = {c for c in completed_ids + in_progress_ids if
             (completed_ids + in_progress_ids).count(c) > 1}
    if dupes:
        errors.append(f"Duplicate course selections: {sorted(dupes)}.")

    for entry in completed_courses:
        cid = str(entry.get("course_id", "")).strip()
        grade = str(entry.get("grade", "")).strip().upper()
        if cid in valid_courses and grade not in VALID_GRADES:
            errors.append(
                f"Course {cid}: grade must be one of {', '.join(VALID_GRADES)}."
            )
        # activity field bounds (only checked when provided)
        for field, lo, hi in (
            ("engagement_score", ENGAGEMENT_MIN, ENGAGEMENT_MAX),
            ("time_spent", TIME_SPENT_MIN, TIME_SPENT_MAX),
        ):
            val = entry.get(field)
            if val is not None and val != "":
                try:
                    v = float(val)
                except (TypeError, ValueError):
                    errors.append(f"Course {cid}: {field} must be a number.")
                else:
                    if not (lo <= v <= hi):
                        errors.append(
                            f"Course {cid}: {field} must be within [{lo}, {hi}]."
                        )
        lectures = entry.get("lectures_watched")
        if lectures is not None and lectures != "":
            try:
                lv = int(float(lectures))
            except (TypeError, ValueError):
                errors.append(f"Course {cid}: lectures_watched must be an integer.")
            else:
                if not (LECTURES_MIN <= lv <= LECTURES_MAX):
                    errors.append(
                        f"Course {cid}: lectures_watched must be within "
                        f"[{LECTURES_MIN}, {LECTURES_MAX}]."
                    )

    # --- advisory consistency checks (non-blocking) --------------------------
    passed_claimed = set(completed_ids)
    for cid in completed_ids:
        unmet = helpers.unmet_prerequisites(cid, prereq_map, passed_claimed)
        if unmet:
            names = ", ".join(sorted(unmet))
            warnings.append(
                f"{cid} ({course_names.get(cid, '?')}): prerequisites {names} "
                "are not in the claimed completed courses — allowed as "
                "transfer credit, but verify."
            )

    # difficulty vs academic level (uses generator's ALLOWED_DIFFICULTY)
    from data_generation.generate_dataset import ALLOWED_DIFFICULTY

    for cid in completed_ids:
        row = courses.loc[courses["course_id"].astype(str) == cid]
        if row.empty:
            continue
        allowed = set(ALLOWED_DIFFICULTY.get(academic_level, ()))
        diff = row.iloc[0]["difficulty"]
        if diff not in allowed:
            warnings.append(
                f"{cid}: difficulty '{diff}' exceeds what a "
                f"{academic_level} student normally takes {sorted(allowed)}."
            )

    return errors, warnings


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    """Write df to `path` via temp file + os.replace (no partial writes)."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def create_student(
    *,
    student_id: str,
    name: str,
    major: str,
    academic_level: str,
    interests: list[str],
    completed_courses: list[dict[str, Any]],
    in_progress_courses: list[str],
    data_dir: Path | str = config.DATA_DIR,
    enrollment_date: str | None = None,
) -> dict[str, Any]:
    """Validate and persist a new student across the three CSVs.

    Returns a summary dict. Raises ValueError on validation errors —
    before any file is touched. On an unexpected write failure, original
    file bytes are restored.
    """
    data_dir = Path(data_dir)
    students_path = data_dir / STUDENT_CSV
    enrollments_path = data_dir / ENROLLMENTS_CSV
    activity_path = data_dir / ACTIVITY_CSV

    students = _read_csv(data_dir, STUDENT_CSV)
    enrollments = _read_csv(data_dir, ENROLLMENTS_CSV)
    activity = _read_csv(data_dir, ACTIVITY_CSV)
    courses = pd.read_csv(data_dir / "courses.csv", dtype=str, keep_default_na=False)

    errors, warnings = validate_new_student(
        student_id=student_id,
        name=name,
        major=major,
        academic_level=academic_level,
        interests=interests,
        completed_courses=completed_courses,
        in_progress_courses=in_progress_courses,
        courses=courses,
        existing_student_ids=students["student_id"].tolist(),
    )
    if errors:
        raise ValueError("; ".join(errors))

    sid = student_id.strip()
    today = enrollment_date or date.today().isoformat()

    # --- build rows ---------------------------------------------------------
    student_row = pd.DataFrame(
        [
            {
                "student_id": sid,
                "name": name.strip(),
                "major": major,
                "academic_level": academic_level,
                "interests": ";".join(i.strip() for i in interests if str(i).strip()),
            }
        ]
    )

    e_start = _next_enrollment_id(enrollments)
    a_start = _next_activity_id(activity)
    enrollment_rows: list[dict[str, str]] = []
    activity_rows: list[dict[str, str]] = []
    seq_e, seq_a = e_start, a_start

    for entry in completed_courses:
        cid = str(entry["course_id"]).strip()
        enrollment_rows.append(
            {
                "enrollment_id": f"E{seq_e:05d}",
                "student_id": sid,
                "course_id": cid,
                "grade": str(entry.get("grade", "")).strip().upper(),
                "completed": "1",
                "enrollment_date": today,
            }
        )
        activity_rows.append(
            {
                "activity_id": f"A{seq_a:05d}",
                "student_id": sid,
                "course_id": cid,
                "time_spent": str(entry.get("time_spent") or 30.0),
                "lectures_watched": str(entry.get("lectures_watched") or 10),
                "engagement_score": str(entry.get("engagement_score") or 75.0),
            }
        )
        seq_e += 1
        seq_a += 1

    for cid in in_progress_courses:
        cid = str(cid).strip()
        enrollment_rows.append(
            {
                "enrollment_id": f"E{seq_e:05d}",
                "student_id": sid,
                "course_id": cid,
                "grade": "",
                "completed": "0",
                "enrollment_date": today,
            }
        )
        # No activity row: engagement telemetry is only meaningful for
        # courses actually being studied, and fabricated zeros would
        # distort the engagement_fit component of profile matching.
        seq_e += 1

    new_students = pd.concat([students, student_row], ignore_index=True)
    new_enrollments = (
        pd.concat([enrollments, pd.DataFrame(enrollment_rows)], ignore_index=True)
        if enrollment_rows
        else enrollments
    )
    new_activity = (
        pd.concat([activity, pd.DataFrame(activity_rows)], ignore_index=True)
        if activity_rows
        else activity
    )

    # --- atomic-ish multi-file write with byte backup/restore ------------------
    targets = [
        (students_path, new_students),
        (enrollments_path, new_enrollments),
        (activity_path, new_activity),
    ]
    backups = {path: path.read_bytes() for path, _ in targets}
    try:
        for path, df in targets:
            _write_csv_atomic(path, df)
    except Exception:
        for path, blob in backups.items():
            path.write_bytes(blob)
        raise

    return {
        "student_id": sid,
        "name": name.strip(),
        "major": major,
        "academic_level": academic_level,
        "interests": interests,
        "n_completed": len(completed_courses),
        "n_in_progress": len(in_progress_courses),
        "enrollments_added": len(enrollment_rows),
        "activity_added": len(activity_rows),
        "warnings": warnings,
        "enrollment_date": today,
    }
