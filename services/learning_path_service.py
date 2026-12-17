"""
Personalized learning path generation.

Builds an ordered course sequence for one student by extending the
eligibility rule used everywhere else in the project:

    a course may be scheduled once every prerequisite is either
    PASSED or scheduled earlier in the same path.

The path is produced in STAGES. Each stage scores every currently
legal course with the SAME components the hybrid engine fuses
(collaborative filtering, association rules, profile matching) and the
same fusion function — no new recommendation algorithm. All courses
legal in a stage are appended in fused-score order; they then count as
"completed" for prerequisite purposes in the next stage, which is what
lets multi-level paths (e.g. C02 -> C05 -> C18) unfold.

Consequences of the design:

- Stage-1 entries are identical to hybrid_recommendations() output:
  same legal set, same scores, same order.
- Within a stage no course can depend on another stage-mate (a course
  whose prerequisite is unscheduled is not legal yet), so score order
  inside a stage never violates a prerequisite.
- Scores for later stages are PROJECTED: association rules treat
  scheduled courses as if completed, and profile/CF signals are the
  student's real ones. Entries carry their stage so the UI can say so.
- Courses that can never be scheduled (failed/in-progress prerequisite,
  invalid prerequisite reference, prerequisite cycle) are reported in
  `unavailable` with an explicit reason instead of being dropped.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from algorithms import (
    collaborative_filtering,
    hybrid_recommender,
    profile_matching,
)
from services import recommendation_service as svc
from utils import helpers

BLOCK_INVALID_REFERENCE = "invalid_prerequisite_reference"
BLOCK_UNPASSED_PREREQUISITE = "unpassed_prerequisite"
BLOCK_CYCLE = "prerequisite_cycle"
BLOCK_DEPENDENT = "blocked_by_unavailable_prerequisites"

BLOCK_REASONS = {
    BLOCK_INVALID_REFERENCE: "Prerequisite does not exist in the catalog",
    BLOCK_UNPASSED_PREREQUISITE: "Requires a course that was attempted but not passed",
    BLOCK_CYCLE: "Part of a prerequisite cycle — cannot be ordered",
    BLOCK_DEPENDENT: "Depends on other unavailable courses",
}


# ---------------------------------------------------------------------------
# Stage scoring — reuses the hybrid engine's own components
# ---------------------------------------------------------------------------


def _stage_fused_scores(
    student_id: str,
    satisfied: set[str],
    legal_ids: list[str],
    ctx: dict[str, Any],
) -> pd.DataFrame:
    """Hybrid-fused scores for `legal_ids` under `satisfied`.

    `satisfied` plays the role of "passed courses" for BOTH the legality
    gate (already applied by the caller) and association-rule antecedents.
    """
    courses_by_id = ctx["courses_by_id"]

    if ctx["neighbor_ids"]:
        cf_df = collaborative_filtering._score_candidates(
            student_id,
            legal_ids,
            ctx["neighbor_ids"],
            ctx["similarities"],
            ctx["grade_matrix"],
        )
    else:
        cf_df = collaborative_filtering._empty_recommendations()

    candidates = courses_by_id.loc[legal_ids].reset_index()
    profile_df = profile_matching.score_courses_for_student(
        ctx["profile_context"], candidates, ctx["engagement"]
    )
    assoc_scores = hybrid_recommender.association_scores_for_student(
        satisfied, ctx["rule_index"]
    )
    return hybrid_recommender.fuse_student_recommendations(
        cf_df, profile_df, assoc_scores, set(legal_ids)
    )


def _build_context(student_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Precompute everything stage scoring needs, once per student."""
    frames = bundle["frames"]
    students = frames["students"]
    courses = frames["courses"]
    enrollments = frames["enrollments"]
    activity = frames["activity"]

    student_row = students.loc[students["student_id"] == student_id]
    if student_row.empty:
        raise ValueError(f"Unknown student_id: {student_id!r}")

    try:
        neighbors = collaborative_filtering.find_similar_students(
            bundle["similarity_matrix"], student_id
        )
    except ValueError:
        neighbors = pd.DataFrame(columns=["student_id", "similarity"])

    return {
        "courses_by_id": courses.set_index("course_id"),
        "profile_context": profile_matching.build_student_context(
            student_row.iloc[0], enrollments
        ),
        "engagement": profile_matching._category_engagement_means(
            activity, courses, student_id
        ),
        "neighbor_ids": neighbors["student_id"].tolist(),
        "similarities": (
            neighbors.set_index("student_id")["similarity"]
            if not neighbors.empty
            else pd.Series(dtype=float)
        ),
        "grade_matrix": bundle["grade_matrix"],
        "rule_index": bundle["association"]["rule_index"],
    }


# ---------------------------------------------------------------------------
# Prerequisite-cycle detection (iterative DFS, three colors)
# ---------------------------------------------------------------------------


def _cycle_members(
    course_ids: set[str], prerequisite_map: dict[str, frozenset[str]]
) -> set[str]:
    """Course ids inside `course_ids` that lie on a prerequisite cycle.

    Edges point course -> its prerequisites, restricted to `course_ids`.
    A node is in a cycle iff it can reach itself; computed with an
    iterative DFS per node (catalogs here are tiny — ≤ a few dozen).
    """
    members: set[str] = set()
    for start in course_ids:
        # DFS from start's prerequisites looking for a path back to start.
        stack = [p for p in prerequisite_map.get(start, frozenset())
                 if p in course_ids]
        seen: set[str] = set()
        while stack:
            node = stack.pop()
            if node == start:
                members.add(start)
                break
            if node in seen:
                continue
            seen.add(node)
            stack.extend(
                p for p in prerequisite_map.get(node, frozenset())
                if p in course_ids and p not in seen
            )
    return members


# ---------------------------------------------------------------------------
# Path planning core (pure — testable without Streamlit or real CSVs)
# ---------------------------------------------------------------------------


def _plan_path(
    student_id: str,
    courses: pd.DataFrame,
    prerequisite_map: dict[str, frozenset[str]],
    history: dict[str, set[str]],
    score_stage,
) -> dict[str, Any]:
    """Ordered path + unavailability report.

    `score_stage(satisfied, legal_ids) -> fused-score DataFrame` is the
    only engine touchpoint, which keeps this function testable with a
    stub. `history` uses the preprocess convention: attempted / finished
    / passed sets.
    """
    catalog_ids = list(courses["course_id"])
    catalog_set = set(catalog_ids)
    meta = courses.set_index("course_id")
    attempted = set(history.get("attempted", set()))
    passed = set(history.get("passed", set()))

    satisfied = set(passed)
    scheduled: set[str] = set()
    position_of: dict[str, int] = {}
    path_entries: list[dict[str, Any]] = []
    stages = 0

    # Safety bound: each stage must schedule >= 1 new course, so the
    # loop can never exceed len(catalog_ids) iterations.
    for _ in range(len(catalog_ids) + 1):
        legal = [
            cid for cid in catalog_ids
            if cid not in attempted
            and cid not in scheduled
            and prerequisite_map.get(cid, frozenset()) <= satisfied
        ]
        if not legal:
            break
        stages += 1
        fused = score_stage(satisfied, legal)
        if fused.empty:
            break
        for row in fused.itertuples(index=False):
            cid = row.course_id
            prereqs = sorted(prerequisite_map.get(cid, frozenset()))
            prereq_info = []
            for pid in prereqs:
                if pid in passed:
                    status = "passed"
                elif pid in position_of:
                    status = "scheduled"
                else:
                    status = "unmet"
                prereq_info.append(
                    {
                        "course_id": pid,
                        "course_name": (
                            meta.loc[pid, "course_name"]
                            if pid in meta.index else pid
                        ),
                        "status": status,
                        "path_position": position_of.get(pid),
                    }
                )
            scheduled_prereqs = {
                p["course_id"]: p["path_position"]
                for p in prereq_info if p["status"] == "scheduled"
            }
            position = len(path_entries) + 1
            position_of[cid] = position
            scheduled.add(cid)
            satisfied.add(cid)
            path_entries.append(
                {
                    "position": position,
                    "stage": stages,
                    "course_id": cid,
                    "course_name": (
                        meta.loc[cid, "course_name"]
                        if cid in meta.index else cid
                    ),
                    "category": (
                        meta.loc[cid, "category"]
                        if cid in meta.index else None
                    ),
                    "difficulty": (
                        meta.loc[cid, "difficulty"]
                        if cid in meta.index else None
                    ),
                    "final_score": float(row.final_score),
                    "rank_in_stage": int(row.rank),
                    "contributing_algorithms": row.contributing_algorithms,
                    "prerequisites": prereq_info,
                    "scheduled_prerequisite_positions": scheduled_prereqs,
                    "reason": _entry_reason(
                        stages, int(row.rank), len(legal),
                        float(row.final_score), scheduled_prereqs,
                    ),
                }
            )

    # --- unavailability analysis -------------------------------------------
    remaining = [
        cid for cid in catalog_ids
        if cid not in attempted and cid not in scheduled
    ]
    satisfied_final = satisfied  # passed + every scheduled course
    cycles = _cycle_members(set(remaining), prerequisite_map)

    unavailable = []
    for cid in remaining:
        prereqs = prerequisite_map.get(cid, frozenset())
        unmet = sorted(prereqs - satisfied_final)
        invalid = [p for p in unmet if p not in catalog_set]
        unpassed = [
            p for p in unmet
            if p in catalog_set and p in attempted and p not in passed
        ]
        dependent = [p for p in unmet if p in catalog_set and p not in attempted]

        if invalid:
            block = BLOCK_INVALID_REFERENCE
            detail = ", ".join(invalid)
        elif unpassed:
            block = BLOCK_UNPASSED_PREREQUISITE
            detail = ", ".join(unpassed)
        elif cid in cycles:
            block = BLOCK_CYCLE
            detail = ""
        else:
            block = BLOCK_DEPENDENT
            detail = ", ".join(dependent) if dependent else ", ".join(unmet)

        unavailable.append(
            {
                "course_id": cid,
                "course_name": (
                    meta.loc[cid, "course_name"] if cid in meta.index else cid
                ),
                "block_reason": block,
                "block_reason_label": BLOCK_REASONS[block],
                "unmet_prerequisites": [
                    {
                        "course_id": p,
                        "course_name": (
                            meta.loc[p, "course_name"]
                            if p in meta.index else p
                        ),
                        "in_catalog": p in catalog_set,
                        "attempted": p in attempted,
                    }
                    for p in unmet
                ],
                "detail": detail,
            }
        )

    # --- status ----------------------------------------------------------------
    n_catalog = len(catalog_ids)
    if path_entries:
        status = "ok"
        status_reason = ""
    elif attempted >= catalog_set:
        status = "empty"
        status_reason = (
            "Every catalog course has already been attempted — nothing "
            "remains to recommend."
        )
    elif not catalog_ids:
        status = "empty"
        status_reason = "The course catalog is empty."
    else:
        status = "empty"
        status_reason = (
            "No course can be scheduled: every remaining course has "
            "unmet, invalid, or cyclic prerequisites. See the blocked "
            "courses below."
        )

    scheduled_prereq_edges = sum(
        len(e["scheduled_prerequisite_positions"]) for e in path_entries
    )
    return {
        "student_id": student_id,
        "status": status,
        "status_reason": status_reason,
        "path": path_entries,
        "unavailable": unavailable,
        "stats": {
            "n_path": len(path_entries),
            "n_stages": stages,
            "n_scheduled_prerequisite_edges": scheduled_prereq_edges,
            "n_unavailable": len(unavailable),
            "n_passed": len(passed),
            "n_attempted": len(attempted),
        },
    }


def _entry_reason(
    stage: int,
    rank: int,
    n_legal: int,
    score: float,
    scheduled_prereqs: dict[str, int],
) -> str:
    if stage == 1:
        text = (
            f"Eligible now — hybrid rank #{rank} of {n_legal} currently "
            f"eligible courses (score {score:.1f})."
        )
    else:
        text = (
            f"Stage {stage} — unlocked by earlier path courses; projected "
            f"hybrid rank #{rank} (score {score:.1f})."
        )
    if scheduled_prereqs:
        deps = ", ".join(
            f"{pid} (path #{pos})" for pid, pos in sorted(
                scheduled_prereqs.items(), key=lambda kv: kv[1]
            )
        )
        text += f" Requires earlier path course(s): {deps}."
    return text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Building learning path…")
def generate_learning_path(student_id: str) -> dict[str, Any]:
    """Ordered learning path for one student (cached per student)."""
    bundle = svc.engine_bundle()
    frames = bundle["frames"]
    if student_id not in set(frames["students"]["student_id"]):
        raise ValueError(f"Unknown student_id: {student_id!r}")

    ctx = _build_context(student_id, bundle)
    history = bundle["histories"].get(
        student_id, {"attempted": set(), "passed": set(), "finished": set()}
    )
    plan = _plan_path(
        student_id,
        frames["courses"],
        bundle["prerequisite_map"],
        history,
        lambda satisfied, legal: _stage_fused_scores(
            student_id, satisfied, legal, ctx
        ),
    )

    # In-progress courses are reported separately — they are attempted,
    # so they can never appear in the path itself.
    in_progress = svc.current_enrollments(student_id)
    plan["in_progress"] = [
        {
            "course_id": row.course_id,
            "course_name": row.course_name,
            "category": row.category,
            "difficulty": row.difficulty,
            "enrollment_date": str(row.enrollment_date),
        }
        for row in in_progress.itertuples(index=False)
    ]
    plan["stats"]["n_in_progress"] = len(plan["in_progress"])
    return plan


def learning_path_for_label(label: str) -> dict[str, Any]:
    """Convenience wrapper accepting a 'S001 — Name' selector label."""
    return generate_learning_path(svc.student_id_from_label(label))
