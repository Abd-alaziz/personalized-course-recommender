"""Phase 2 checks: generated dataset schemas, integrity, and planted patterns.

Every assertion is grounded in the generator (data_generation/generate_dataset.py)
and the catalog (data_generation/catalog.py): what columns exist, which values are
legal, how prerequisites gate enrollment, and which statistical relationships the
simulation intentionally plants for the mining phases to recover.
"""

import pandas as pd

import config
from data_generation import generate_dataset as gen
from data_generation.catalog import INTEREST_CATEGORIES, INTERESTS, MAJORS

SEPARATOR = config.MULTI_VALUE_SEPARATOR
ALL_GRADES = [*config.PASSING_GRADES, config.FAILING_GRADE]


def _split_multi(value: str) -> list[str]:
    return [part for part in value.split(SEPARATOR) if part]


def _generated_student_ids(dataset) -> set[str]:
    """IDs of the originally generated students.

    The Add-Student page appends user-created rows to the CSVs (always at
    the end), so invariants that only the *generator* guarantees are
    checked on this subset — the first N_STUDENTS rows.
    """
    return set(dataset["students"]["student_id"].iloc[: config.N_STUDENTS])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


def test_students_schema(dataset):
    assert list(dataset["students"].columns) == gen.STUDENT_COLUMNS


def test_courses_schema(dataset):
    assert list(dataset["courses"].columns) == gen.COURSE_COLUMNS


def test_enrollments_schema(dataset):
    assert list(dataset["enrollments"].columns) == gen.ENROLLMENT_COLUMNS


def test_activity_schema(dataset):
    assert list(dataset["activity"].columns) == gen.ACTIVITY_COLUMNS


def test_table_sizes_match_config(dataset):
    # User-added students (page 7) legitimately extend students/enrollments
    # beyond the generation targets; courses are never appended.
    assert len(dataset["students"]) >= config.N_STUDENTS
    assert len(dataset["courses"]) == config.N_COURSES
    assert len(dataset["enrollments"]) >= config.N_ENROLLMENTS_MIN
    # In-progress enrollments have no activity rows (page 7 design), so
    # activity can be a strict subset of enrollments.
    assert len(dataset["activity"]) <= len(dataset["enrollments"])


# ---------------------------------------------------------------------------
# Identity and referential integrity
# ---------------------------------------------------------------------------


def test_ids_are_unique(dataset):
    assert not dataset["students"]["student_id"].duplicated().any()
    assert not dataset["courses"]["course_id"].duplicated().any()
    assert not dataset["enrollments"]["enrollment_id"].duplicated().any()
    assert not dataset["activity"]["activity_id"].duplicated().any()


def test_enrollment_foreign_keys_resolve(dataset):
    students = dataset["students"]
    courses = dataset["courses"]
    enrollments = dataset["enrollments"]
    assert set(enrollments["student_id"]) <= set(students["student_id"])
    assert set(enrollments["course_id"]) <= set(courses["course_id"])
    # A student enrolls in a given course at most once (generator invariant).
    assert not enrollments.duplicated(subset=["student_id", "course_id"]).any()


def test_activity_rows_align_with_enrollments(dataset):
    # Scoped to generated students: page-7 in-progress enrollments have no
    # activity rows by design, so 1:1 alignment only holds for generated data.
    gen_ids = _generated_student_ids(dataset)
    enrollments = dataset["enrollments"]
    activity = dataset["activity"]
    enrollments = enrollments[enrollments["student_id"].isin(gen_ids)]
    activity = activity[activity["student_id"].isin(gen_ids)]
    pd.testing.assert_frame_equal(
        enrollments[["student_id", "course_id"]].reset_index(drop=True),
        activity[["student_id", "course_id"]].reset_index(drop=True),
    )


def test_every_student_has_enrollments(dataset):
    enrolled = set(dataset["enrollments"]["student_id"])
    assert enrolled == set(dataset["students"]["student_id"])


# ---------------------------------------------------------------------------
# Value domains
# ---------------------------------------------------------------------------


def test_categorical_values_are_valid(dataset):
    students = dataset["students"]
    courses = dataset["courses"]
    assert students["academic_level"].isin(config.ACADEMIC_LEVELS).all()
    assert students["major"].isin(MAJORS).all()
    assert courses["difficulty"].isin(config.DIFFICULTY_LEVELS).all()
    assert courses["category"].ne("").all()

    interest_values = students["interests"].map(_split_multi)
    assert all(set(values) <= set(INTERESTS) for values in interest_values)
    assert interest_values.map(len).between(1, 3).all()


def test_completed_flag_and_grade_consistency(dataset):
    enrollments = dataset["enrollments"]
    assert enrollments["completed"].isin([0, 1]).all()

    finished = enrollments["completed"] == 1
    assert enrollments.loc[finished, "grade"].isin(ALL_GRADES).all()
    # In-progress rows keep a blank grade (CSV empty cell -> "").
    assert (enrollments.loc[~finished, "grade"] == "").all()


def test_enrollment_dates_are_valid_iso_dates(dataset):
    dates = pd.to_datetime(dataset["enrollments"]["enrollment_date"], errors="raise")
    assert dates.notna().all()


def test_activity_values_are_plausible(dataset):
    activity = dataset["activity"]
    assert (activity["time_spent"] > 0).all()
    assert (activity["lectures_watched"] >= 1).all()
    assert activity["engagement_score"].between(0, 100).all()


# ---------------------------------------------------------------------------
# Prerequisite and academic-level rules
# ---------------------------------------------------------------------------


def test_prerequisites_passed_before_enrollment(dataset):
    courses = dataset["courses"].set_index("course_id")
    # Scoped to generated students: user-added students may claim transfer
    # credit that skips prerequisites (page 7 shows a warning, allows it).
    gen_ids = _generated_student_ids(dataset)
    enrollments = dataset["enrollments"]
    enrollments = enrollments[enrollments["student_id"].isin(gen_ids)]

    def prerequisites(course_id: str) -> list[str]:
        raw = courses.at[course_id, "prerequisites"]
        return _split_multi(raw)

    passed = enrollments[
        (enrollments["completed"] == 1)
        & (enrollments["grade"].isin(config.PASSING_GRADES))
    ]
    # Per student: course_id -> earliest passing enrollment date.
    history: dict[str, dict[str, str]] = {}
    for row in passed.itertuples(index=False):
        history.setdefault(row.student_id, {})[row.course_id] = row.enrollment_date

    rows = enrollments.assign(
        enrolled_on=pd.to_datetime(enrollments["enrollment_date"])
    ).itertuples(index=False)

    checks = 0
    for row in rows:
        for prereq in prerequisites(row.course_id):
            passed_on = history.get(row.student_id, {}).get(prereq)
            assert passed_on is not None, (
                f"{row.student_id} took {row.course_id} without passing {prereq}"
            )
            assert pd.Timestamp(passed_on) < row.enrolled_on, (
                f"{row.student_id} passed {prereq} on {passed_on}, "
                f"not before {row.course_id} on {row.enrollment_date}"
            )
            checks += 1
    # The catalog has prerequisites, so the check must actually run.
    assert checks > 0


def test_difficulty_allowed_for_academic_level(dataset):
    merged = dataset["enrollments"].merge(
        dataset["students"][["student_id", "academic_level"]], on="student_id"
    ).merge(
        dataset["courses"][["course_id", "difficulty"]], on="course_id"
    )
    # Scoped to generated students (see _generated_student_ids).
    merged = merged[merged["student_id"].isin(_generated_student_ids(dataset))]
    allowed = merged["academic_level"].map(gen.ALLOWED_DIFFICULTY)
    assert all(
        difficulty in levels
        for difficulty, levels in zip(merged["difficulty"], allowed)
    )


def test_course_load_respects_level_bounds(dataset):
    """LEVEL_COURSE_BOUNDS is a target range, not a hard guarantee.

    The generator stops enrolling once the target is reached, so the upper
    bound always holds. The lower bound can be missed when failed
    prerequisites leave a student with too few eligible courses — rare,
    but possible. We therefore require the upper bound strictly, a
    non-empty transcript, and that nearly all students land in range.
    """
    gen_ids = _generated_student_ids(dataset)
    counts = dataset["enrollments"].groupby("student_id").size()
    counts = counts[counts.index.isin(gen_ids)]
    levels = dataset["students"].set_index("student_id")["academic_level"]

    below_min = 0
    for student_id, n_courses in counts.items():
        low, high = gen.LEVEL_COURSE_BOUNDS[levels[student_id]]
        assert 1 <= n_courses <= high, (
            f"{student_id} ({levels[student_id]}) has {n_courses} courses"
        )
        if n_courses < low:
            below_min += 1
    assert below_min / len(counts) <= 0.10


# ---------------------------------------------------------------------------
# Planted statistical relationships (what the mining phases should recover)
# ---------------------------------------------------------------------------


def _finished_enrollments(dataset) -> pd.DataFrame:
    finished = dataset["enrollments"][dataset["enrollments"]["completed"] == 1]
    return finished.merge(
        dataset["courses"][["course_id", "difficulty", "category"]], on="course_id"
    )


def test_grade_points_decrease_with_difficulty(dataset):
    """Average grade points: Beginner > Intermediate > Advanced.

    Stronger students reach advanced courses after passing prerequisites,
    so this ordering is expected — a raw failure-rate ordering is not.
    """
    finished = _finished_enrollments(dataset)
    finished["points"] = finished["grade"].map(config.CF_GRADE_SCALE)

    mean_points = finished.groupby("difficulty")["points"].mean()
    assert (
        mean_points["Beginner"]
        > mean_points["Intermediate"]
        > mean_points["Advanced"]
    )


def test_engagement_increases_with_grade(dataset):
    finished = _finished_enrollments(dataset).merge(
        dataset["activity"][["student_id", "course_id", "engagement_score"]],
        on=["student_id", "course_id"],
    )
    mean_engagement = finished.groupby("grade")["engagement_score"].mean()
    assert mean_engagement["A"] > mean_engagement["C"] > mean_engagement["F"]


def test_interest_match_improves_grades(dataset):
    students = dataset["students"]
    finished = _finished_enrollments(dataset)
    finished["points"] = finished["grade"].map(config.CF_GRADE_SCALE)

    interest_lookup = students.set_index("student_id")["interests"].to_dict()

    def matched(row) -> bool:
        interests = _split_multi(interest_lookup[row.student_id])
        allowed: set[str] = set()
        for interest in interests:
            allowed.update(INTEREST_CATEGORIES.get(interest, ()))
        return row.category in allowed

    finished["matched"] = finished.apply(matched, axis=1)
    assert (
        finished.loc[finished["matched"], "points"].mean()
        > finished.loc[~finished["matched"], "points"].mean()
    )


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_dataset_reproducible_with_fixed_seed(dataset):
    """Regenerating with config.RANDOM_SEED reproduces the generated prefix.

    User-added students (page 7) are appended after the generated rows, so
    the CSVs are compared row-for-row only over the generated prefix.
    """
    frames = gen.generate_all(seed=config.RANDOM_SEED, write=False)
    for key in ("students", "courses", "enrollments", "activity"):
        expected = frames[key]
        actual = dataset[key].iloc[: len(expected)]
        pd.testing.assert_frame_equal(expected, actual.reset_index(drop=True))
