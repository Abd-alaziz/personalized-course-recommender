"""
User-based collaborative filtering with cosine similarity.

Phase 6. Students are represented by their grade-point vectors over the
course catalog (preprocessing.build_grade_matrix, values from
config.CF_GRADE_SCALE). Cosine similarity finds students with similar
grade/enrollment patterns; recommended courses are scored by a
similarity-weighted average of what those neighbors achieved.

Design notes
------------
- Similarity input is the grade matrix: finished attempts only, grade
  points A=4..F=0, missing = NaN. For cosine, NaN becomes 0 — a course the
  student never finished contributes nothing. F=0 and "never attempted"
  are indistinguishable to cosine (both are zero evidence), which is the
  conservative choice: missing data is never treated as a negative rating.
- Students with fewer than config.CF_MIN_INTERACTIONS finished courses get
  a zeroed similarity row: they are neither useful neighbors nor targets
  (the hybrid engine falls back to profile matching for them).
- Candidates must pass TWO filters: prerequisites satisfied by the target's
  PASSED courses (preprocessing.eligible_course_ids) and not already
  attempted in any state (pass / fail / in progress).
- Recommendation score for course c:
      score(c) = sum(sim(u,v) * grade(v,c)) / sum(sim(u,v))
  over neighbors v who finished c. It is a similarity-weighted average
  grade point in [0, 4] — a ranking score, not a probability.
- `n_neighbors` counts how many similar students contributed to the score,
  for explainability in the UI.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

import config
from preprocessing import preprocess
from utils.helpers import build_prerequisite_map, eligible_course_ids

RECOMMENDATION_COLUMNS = ["course_id", "score", "rank", "n_neighbors"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_grade_matrix(grade_matrix: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(grade_matrix, pd.DataFrame):
        raise ValueError("grade_matrix must be a pandas DataFrame.")
    if grade_matrix.empty:
        return grade_matrix
    return grade_matrix.astype(float)


def _validate_min_interactions(min_interactions: int) -> int:
    if not isinstance(min_interactions, int) or isinstance(min_interactions, bool):
        raise ValueError(f"min_interactions must be an int, got {min_interactions!r}.")
    if min_interactions < 1:
        raise ValueError(f"min_interactions must be >= 1, got {min_interactions}.")
    return min_interactions


def _empty_recommendations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "course_id": pd.Series(dtype=object),
            "score": pd.Series(dtype=float),
            "rank": pd.Series(dtype=int),
            "n_neighbors": pd.Series(dtype=int),
        }
    )


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------


def calculate_student_similarity(
    grade_matrix: pd.DataFrame,
    min_interactions: int | None = None,
) -> pd.DataFrame:
    """Cosine similarity between every pair of student grade vectors.

    Rows/columns are student_ids; diagonal is 1.0 for eligible students.
    Students with fewer than `min_interactions` finished courses (default
    config.CF_MIN_INTERACTIONS) are zeroed out — they cannot be neighbors
    and cannot receive CF recommendations.
    """
    threshold = (
        config.CF_MIN_INTERACTIONS if min_interactions is None else min_interactions
    )
    threshold = _validate_min_interactions(threshold)

    matrix = _validate_grade_matrix(grade_matrix)
    if matrix.empty:
        return pd.DataFrame(index=matrix.index, columns=matrix.index, dtype=float)

    finished_counts = matrix.notna().sum(axis=1)
    enough_history = finished_counts >= threshold

    # NaN -> 0 for cosine; low-history students are zeroed entirely.
    vectors = matrix.fillna(0.0).to_numpy(dtype=float)
    vectors[~enough_history.to_numpy()] = 0.0

    similarity = cosine_similarity(vectors)
    result = pd.DataFrame(
        similarity, index=matrix.index, columns=matrix.index, dtype=float
    )
    # Defensive: cosine of a zero vector is already 0, but guarantee it.
    result.loc[~enough_history, :] = 0.0
    result.loc[:, ~enough_history] = 0.0
    return result


def find_similar_students(
    similarity_matrix: pd.DataFrame,
    student_id: str,
    top_k: int | None = None,
) -> pd.DataFrame:
    """Nearest neighbors of a student, most similar first.

    Returns DataFrame [student_id, similarity]; excludes self and any
    neighbor with similarity <= 0. `top_k` defaults to
    config.CF_TOP_SIMILAR_STUDENTS.
    """
    if not isinstance(similarity_matrix, pd.DataFrame):
        raise ValueError("similarity_matrix must be a pandas DataFrame.")
    if student_id not in similarity_matrix.index:
        raise ValueError(f"Unknown student_id: {student_id!r}")
    k = config.CF_TOP_SIMILAR_STUDENTS if top_k is None else top_k
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"top_k must be a positive int, got {top_k!r}.")

    scores = similarity_matrix.loc[student_id].drop(index=student_id, errors="ignore")
    neighbors = pd.DataFrame(
        {"student_id": scores.index, "similarity": scores.to_numpy()}
    )
    neighbors = neighbors[neighbors["similarity"] > 0]
    # Deterministic order: similarity desc, student_id asc for ties.
    neighbors = neighbors.sort_values(
        ["similarity", "student_id"], ascending=[False, True], kind="mergesort"
    ).head(k)
    return neighbors.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Recommendation scoring
# ---------------------------------------------------------------------------


def _candidate_course_ids(
    courses: pd.DataFrame,
    prerequisite_map: dict[str, frozenset[str]],
    history: dict[str, set[str]],
) -> list[str]:
    """Eligible (prerequisites met by passed courses) and never attempted."""
    eligible = eligible_course_ids(courses, prerequisite_map, history["passed"])
    attempted = history["attempted"]
    return [cid for cid in eligible if cid not in attempted]


def _score_candidates(
    student_id: str,
    candidate_ids: list[str],
    neighbor_ids: list[str],
    similarities: pd.Series,
    grade_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Similarity-weighted average grade per candidate course."""
    if not candidate_ids or not neighbor_ids:
        return _empty_recommendations()

    neighbor_ratings = grade_matrix.reindex(index=neighbor_ids, columns=candidate_ids)
    weights = similarities.reindex(neighbor_ids).fillna(0.0)

    has_rating = neighbor_ratings.notna()
    numerator = neighbor_ratings.fillna(0.0).mul(weights, axis=0).sum(axis=0)
    denominator = has_rating.mul(weights, axis=0).sum(axis=0)
    n_neighbors = has_rating.sum(axis=0).astype(int)

    scores = (numerator / denominator.replace(0, np.nan)).dropna()
    scores = scores[scores.index.isin(candidate_ids)]
    if scores.empty:
        return _empty_recommendations()

    result = pd.DataFrame(
        {
            "course_id": scores.index,
            "score": scores.to_numpy(dtype=float),
            "n_neighbors": n_neighbors.reindex(scores.index).to_numpy(dtype=int),
        }
    )
    # Rank by score desc; course_id asc for deterministic ties.
    result = result.sort_values(
        ["score", "course_id"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    return result[RECOMMENDATION_COLUMNS]


def recommend_courses_for_student(
    student_id: str,
    grade_matrix: pd.DataFrame,
    similarity_matrix: pd.DataFrame,
    courses: pd.DataFrame,
    enrollments: pd.DataFrame,
    top_k: int | None = None,
) -> pd.DataFrame:
    """Ranked CF recommendations for one student.

    Columns: course_id, score (similarity-weighted grade points, 0–4),
    rank, n_neighbors. Empty DataFrame when the student has too little
    history, no neighbors, or no eligible candidates.
    """
    for name, frame in (
        ("grade_matrix", grade_matrix),
        ("similarity_matrix", similarity_matrix),
    ):
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{name} must be a pandas DataFrame.")
    if student_id not in grade_matrix.index:
        raise ValueError(f"Unknown student_id: {student_id!r}")
    if student_id not in similarity_matrix.index:
        raise ValueError(f"Unknown student_id: {student_id!r}")

    history = preprocess.student_course_history(enrollments, student_id)
    prerequisite_map = build_prerequisite_map(courses)
    candidates = _candidate_course_ids(courses, prerequisite_map, history)
    if not candidates:
        return _empty_recommendations()

    k = config.CF_TOP_SIMILAR_STUDENTS if top_k is None else top_k
    neighbors = find_similar_students(similarity_matrix, student_id, top_k=k)
    if neighbors.empty:
        return _empty_recommendations()

    similarities = neighbors.set_index("student_id")["similarity"]
    recommendations = _score_candidates(
        student_id,
        candidates,
        neighbors["student_id"].tolist(),
        similarities,
        grade_matrix,
    )
    if top_k is not None:
        recommendations = recommendations.head(top_k)
    return recommendations.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Batch entry point
# ---------------------------------------------------------------------------


def run_collaborative_filtering(
    frames: dict[str, pd.DataFrame],
    student_ids: list[str] | None = None,
    min_interactions: int | None = None,
) -> dict[str, Any]:
    """Run CF for one or all students.

    Returns {
        "similarity_matrix": student x student cosine similarities,
        "recommendations": long DataFrame with columns
            student_id, course_id, score, rank, n_neighbors,
    }
    """
    preprocess._validate_frames(frames)
    courses = frames["courses"]
    enrollments = frames["enrollments"]

    grade_matrix = preprocess.build_grade_matrix(enrollments, courses)
    similarity_matrix = calculate_student_similarity(
        grade_matrix, min_interactions=min_interactions
    )
    histories = preprocess.build_course_histories(enrollments)
    prerequisite_map = build_prerequisite_map(courses)

    if student_ids is None:
        student_ids = list(grade_matrix.index)
    else:
        unknown = [sid for sid in student_ids if sid not in grade_matrix.index]
        if unknown:
            raise ValueError(f"Unknown student_ids: {unknown}")

    rows: list[pd.DataFrame] = []
    for student_id in student_ids:
        history = histories.get(student_id, {"attempted": set(), "passed": set()})
        candidates = _candidate_course_ids(courses, prerequisite_map, history)
        neighbors = find_similar_students(similarity_matrix, student_id)
        if not candidates or neighbors.empty:
            continue
        similarities = neighbors.set_index("student_id")["similarity"]
        recs = _score_candidates(
            student_id,
            candidates,
            neighbors["student_id"].tolist(),
            similarities,
            grade_matrix,
        )
        if not recs.empty:
            recs.insert(0, "student_id", student_id)
            rows.append(recs)

    recommendations = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(
            columns=["student_id", *RECOMMENDATION_COLUMNS]
        )
    )
    return {
        "similarity_matrix": similarity_matrix,
        "recommendations": recommendations,
    }
