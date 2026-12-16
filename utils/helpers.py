"""
Small shared functions (IDs, score normalization, prerequisite checks).

Used by preprocessing, the recommendation algorithms, the hybrid engine,
and evaluation so the same rules are not re-implemented in each module.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import config


def project_root() -> Path:
    """Return the repository root (directory that contains app.py)."""
    return config.PROJECT_ROOT


def data_files_exist() -> bool:
    """True when all four expected CSV files are present."""
    return all(
        path.is_file()
        for path in (
            config.STUDENTS_CSV,
            config.COURSES_CSV,
            config.ENROLLMENTS_CSV,
            config.LEARNING_ACTIVITY_CSV,
        )
    )


# ---------------------------------------------------------------------------
# Multi-value CSV cells
# ---------------------------------------------------------------------------


def split_multi_value(value: object) -> list[str]:
    """Split a ';'-joined CSV cell into trimmed, non-empty parts.

    Returns [] for missing/empty values so callers never see [''].
    """
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [
        part.strip()
        for part in text.split(config.MULTI_VALUE_SEPARATOR)
        if part.strip()
    ]


# ---------------------------------------------------------------------------
# Prerequisite rules
# ---------------------------------------------------------------------------


def build_prerequisite_map(courses: pd.DataFrame) -> dict[str, frozenset[str]]:
    """course_id -> frozenset of prerequisite course_ids."""
    return {
        row.course_id: frozenset(split_multi_value(row.prerequisites))
        for row in courses.itertuples(index=False)
    }


def unmet_prerequisites(
    course_id: str,
    prerequisite_map: dict[str, frozenset[str]],
    satisfied_ids: set[str] | frozenset[str],
) -> frozenset[str]:
    """Prerequisites of `course_id` that are not yet satisfied."""
    return prerequisite_map.get(course_id, frozenset()) - set(satisfied_ids)


def eligible_course_ids(
    courses: pd.DataFrame,
    prerequisite_map: dict[str, frozenset[str]],
    satisfied_ids: set[str] | frozenset[str],
) -> list[str]:
    """Course IDs whose prerequisites are all inside `satisfied_ids`.

    `satisfied_ids` is normally the student's PASSED courses — the same rule
    the dataset generator uses to unlock later courses.
    """
    satisfied = set(satisfied_ids)
    return [
        course_id
        for course_id in courses["course_id"]
        if not unmet_prerequisites(course_id, prerequisite_map, satisfied)
    ]


# ---------------------------------------------------------------------------
# Score normalization
# ---------------------------------------------------------------------------


def min_max_normalize(values: pd.Series) -> pd.Series:
    """Scale a score series to [0, 1].

    Constant, empty, or all-NaN input maps to 0.0 — a component with no
    signal contributes nothing instead of dividing by zero.
    """
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    low = numeric.min()
    high = numeric.max()
    span = high - low
    if not np.isfinite(span) or span == 0:
        return pd.Series(0.0, index=numeric.index)
    return (numeric - low) / span
