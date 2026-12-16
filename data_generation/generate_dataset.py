"""
Generate a reproducible synthetic university dataset.

The process is deliberately not uniform random sampling. Each student has a
major, a primary interest, and a latent ability. Courses are taken by walking
that interest's track, and a course is eligible only when:

- its difficulty is allowed for the student's academic level
- every prerequisite has already been passed (grades A–D)

Grades depend on ability, engagement, interest match, and difficulty.
That is why an Artificial Intelligence student is likely to pass Python and
Statistics and then Machine Learning, while a first-year student stops at
beginner courses. Those regularities are what Apriori and FP-Growth should
recover later. They are not hard-coded association rules.

`completed = 1` means the attempt has a final grade (including F).
`completed = 0` means the course is in progress and the grade is blank.
Only passing grades unlock prerequisites. Phase 3 should build market-basket
transactions from passed courses, not from failed or in-progress attempts.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data_generation.catalog import (
    BY_ID,
    COURSES,
    FIRST_NAMES,
    INTERESTS,
    LAST_NAMES,
    MACHINE_LEARNING_ID,
    MAJOR_CATEGORIES,
    MAJOR_PRIMARY_INTERESTS,
    MAJOR_PRIMARY_WEIGHTS,
    MAJOR_WEIGHTS,
    MAJORS,
    TRACKS,
    categories_for_interests,
    machine_learning_probability,
)

# Course-load bounds keep the enrollment total inside config limits when
# academic levels are balanced (about 100 students per year at N=400).
LEVEL_COURSE_BOUNDS: dict[str, tuple[int, int]] = {
    "Year 1": (5, 6),
    "Year 2": (12, 15),
    "Year 3": (16, 20),
    "Year 4": (19, 23),
}

ALLOWED_DIFFICULTY: dict[str, frozenset[str]] = {
    "Year 1": frozenset({"Beginner"}),
    "Year 2": frozenset({"Beginner", "Intermediate"}),
    "Year 3": frozenset({"Beginner", "Intermediate", "Advanced"}),
    "Year 4": frozenset({"Beginner", "Intermediate", "Advanced"}),
}

# Spread transcripts from the student's first term through December 2026.
LEVEL_START: dict[str, date] = {
    "Year 1": date(2026, 9, 6),
    "Year 2": date(2025, 9, 6),
    "Year 3": date(2024, 9, 6),
    "Year 4": date(2023, 9, 6),
}
TERM_END = date(2026, 12, 1)

LECTURES_BY_DIFFICULTY = {"Beginner": 12, "Intermediate": 16, "Advanced": 20}

STUDENT_COLUMNS = ["student_id", "name", "major", "academic_level", "interests"]
COURSE_COLUMNS = [
    "course_id",
    "course_name",
    "category",
    "difficulty",
    "description",
    "prerequisites",
    "skills",
]
ENROLLMENT_COLUMNS = [
    "enrollment_id",
    "student_id",
    "course_id",
    "grade",
    "completed",
    "enrollment_date",
]
ACTIVITY_COLUMNS = [
    "activity_id",
    "student_id",
    "course_id",
    "time_spent",
    "lectures_watched",
    "engagement_score",
]


def _join(values: tuple[str, ...] | list[str]) -> str:
    return config.MULTI_VALUE_SEPARATOR.join(values)


def _split(value: str) -> list[str]:
    if not value:
        return []
    return value.split(config.MULTI_VALUE_SEPARATOR)


def courses_frame() -> pd.DataFrame:
    rows = [
        {
            "course_id": course.course_id,
            "course_name": course.course_name,
            "category": course.category,
            "difficulty": course.difficulty,
            "description": course.description,
            "prerequisites": _join(course.prerequisites),
            "skills": _join(course.skills),
        }
        for course in COURSES
    ]
    return pd.DataFrame(rows, columns=COURSE_COLUMNS)


def _letter_grade(score: float) -> str:
    if score >= 0.86:
        return "A"
    if score >= 0.74:
        return "B"
    if score >= 0.62:
        return "C"
    if score >= 0.50:
        return "D"
    return config.FAILING_GRADE


def _performance_score(
    ability: float,
    engagement: float,
    interest_match: float,
    major_match: float,
    difficulty: str,
    academic_level: str,
    rng: np.random.Generator,
) -> float:
    """Map student and course factors to a 0–1 performance score.

    The score is an internal sampling device. It is not shown to users and
    it is not a calibrated probability of success.
    """
    penalty = {"Beginner": 0.03, "Intermediate": 0.10, "Advanced": 0.18}[difficulty]
    if academic_level == "Year 3" and difficulty == "Advanced":
        penalty += 0.03
    score = (
        0.48 * ability
        + 0.27 * (engagement / 100.0)
        + 0.10 * interest_match
        + 0.05 * major_match
        + 0.22
        - penalty
        + float(rng.normal(0, 0.045))
    )
    return float(np.clip(score, 0.0, 1.0))


def _sample_engagement(
    ability: float,
    interest_match: float,
    major_match: float,
    rng: np.random.Generator,
) -> float:
    raw = (
        32
        + 38 * interest_match
        + 16 * major_match
        + 22 * ability
        + float(rng.normal(0, 7))
    )
    return float(np.clip(raw, 8.0, 99.0))


def _spread_dates(academic_level: str, n_courses: int) -> list[str]:
    """Place courses in time order from the student's first term to Dec 2026."""
    start = LEVEL_START[academic_level]
    if n_courses <= 1:
        return [start.isoformat()]
    span_days = max((TERM_END - start).days, n_courses)
    dates: list[str] = []
    previous: date | None = None
    for index in range(n_courses):
        day = start + timedelta(days=round(index * span_days / (n_courses - 1)))
        if previous is not None and day <= previous:
            day = previous + timedelta(days=1)
        dates.append(day.isoformat())
        previous = day
    return dates


def generate_students(rng: np.random.Generator, n_students: int = config.N_STUDENTS) -> pd.DataFrame:
    """Build student profiles whose major and interests agree with each other."""
    name_pool = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    rng.shuffle(name_pool)

    levels: list[str] = []
    base, extra = divmod(n_students, len(config.ACADEMIC_LEVELS))
    for index, level in enumerate(config.ACADEMIC_LEVELS):
        levels.extend([level] * (base + (1 if index < extra else 0)))
    rng.shuffle(levels)

    major_names = list(MAJORS)
    major_p = np.array([MAJOR_WEIGHTS[name] for name in major_names], dtype=float)

    rows = []
    for index in range(n_students):
        major = str(rng.choice(major_names, p=major_p))
        pool = MAJOR_PRIMARY_INTERESTS[major]
        primary = str(rng.choice(list(pool), p=np.array(MAJOR_PRIMARY_WEIGHTS[major])))
        remaining = [interest for interest in INTERESTS if interest != primary]
        secondary = str(rng.choice(remaining))
        chosen = [primary, secondary]
        if rng.random() < 0.35:
            rest = [interest for interest in remaining if interest != secondary]
            chosen.append(str(rng.choice(rest)))
        rows.append(
            {
                "student_id": f"S{index + 1:03d}",
                "name": name_pool[index],
                "major": major,
                "academic_level": levels[index],
                "interests": _join(chosen),
            }
        )
    return pd.DataFrame(rows, columns=STUDENT_COLUMNS)


def _activity_counts(
    difficulty: str,
    engagement: float,
    in_progress: bool,
    rng: np.random.Generator,
) -> tuple[float, int]:
    n_lectures = LECTURES_BY_DIFFICULTY[difficulty]
    if in_progress:
        watched = max(1, int(round(n_lectures * float(rng.uniform(0.20, 0.65)))))
        time_spent = watched * float(rng.uniform(0.9, 1.8))
    else:
        fraction = float(np.clip(engagement / 100.0 + float(rng.normal(0, 0.05)), 0.35, 1.0))
        watched = max(1, int(round(n_lectures * fraction)))
        time_spent = watched * float(rng.uniform(1.15, 2.5)) + float(rng.uniform(1.0, 8.0))
    return round(time_spent, 1), watched


def generate_enrollments_and_activity(
    students: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate transcripts by walking interest tracks under prerequisite rules."""
    enrollment_rows: list[dict] = []
    activity_rows: list[dict] = []

    for student in students.to_dict(orient="records"):
        interests = _split(student["interests"])
        primary = interests[0]
        secondary = interests[1] if len(interests) > 1 else None
        level = student["academic_level"]
        low, high = LEVEL_COURSE_BOUNDS[level]
        target = int(rng.integers(low, high + 1))
        ability = float(rng.uniform(0.38, 0.96))
        allowed = ALLOWED_DIFFICULTY[level]
        interest_categories = categories_for_interests(interests)
        major_categories = MAJOR_CATEGORIES[student["major"]]

        attempts: list[dict] = []
        passed: set[str] = set()

        def already(course_id: str) -> bool:
            return any(row["course_id"] == course_id for row in attempts)

        def eligible(course_id: str) -> bool:
            if already(course_id):
                return False
            course = BY_ID[course_id]
            if course.difficulty not in allowed:
                return False
            return set(course.prerequisites).issubset(passed)

        def attempt(course_id: str) -> None:
            course = BY_ID[course_id]
            interest_match = 1.0 if course.category in interest_categories else 0.0
            major_match = 1.0 if course.category in major_categories else 0.0
            engagement = _sample_engagement(ability, interest_match, major_match, rng)
            score = _performance_score(
                ability, engagement, interest_match, major_match, course.difficulty, level, rng
            )
            grade = _letter_grade(score)
            attempts.append(
                {
                    "course_id": course_id,
                    "grade": grade,
                    "completed": 1,
                    "engagement": round(engagement, 1),
                    "difficulty": course.difficulty,
                }
            )
            if grade in config.PASSING_GRADES:
                passed.add(course_id)

        for course_id in TRACKS[primary].core:
            if len(attempts) >= target:
                break
            if eligible(course_id):
                attempt(course_id)

        # Students who were not on an AI/DS core can still reach Machine Learning
        # after the prerequisite chain. The probability depends on interest.
        if eligible(MACHINE_LEARNING_ID) and rng.random() < machine_learning_probability(interests):
            if len(attempts) < target:
                attempt(MACHINE_LEARNING_ID)

        if level in {"Year 3", "Year 4"}:
            branch_goal = int(rng.integers(1, 3 if level == "Year 3" else 4))
        else:
            branch_goal = 1 if rng.random() < 0.5 else 0
        branch_ids = list(TRACKS[primary].branches)
        rng.shuffle(branch_ids)
        branches_added = 0
        for course_id in branch_ids:
            if branches_added >= branch_goal or len(attempts) >= target:
                break
            if eligible(course_id):
                attempt(course_id)
                branches_added += 1

        if secondary is not None:
            secondary_added = 0
            for course_id in TRACKS[secondary].core:
                if secondary_added >= 4 or len(attempts) >= target:
                    break
                if already(course_id):
                    continue
                if eligible(course_id) and rng.random() < 0.70:
                    attempt(course_id)
                    secondary_added += 1

        guard = 0
        while len(attempts) < target and guard < len(COURSES):
            guard += 1
            candidates = [course for course in COURSES if eligible(course.course_id)]
            if not candidates:
                break
            weights = []
            for course in candidates:
                weight = 1.0
                if course.category in interest_categories:
                    weight += 4.0
                if course.category in major_categories:
                    weight += 2.0
                if course.difficulty == "Advanced":
                    weight *= 0.65
                weights.append(weight)
            probabilities = np.array(weights, dtype=float)
            probabilities /= probabilities.sum()
            chosen_index = int(rng.choice(len(candidates), p=probabilities))
            attempt(candidates[chosen_index].course_id)

        # The latest course is sometimes still in progress. It is last, so
        # clearing its pass status cannot unlock a course taken after it.
        in_progress_chance = 0.18 if level == "Year 4" else 0.30
        if attempts and rng.random() < in_progress_chance:
            latest = attempts[-1]
            passed.discard(latest["course_id"])
            latest["completed"] = 0
            latest["grade"] = ""
            latest["in_progress"] = True

        dates = _spread_dates(level, len(attempts))
        for attempt_row, enrolled_on in zip(attempts, dates):
            in_progress = bool(attempt_row.get("in_progress", False))
            time_spent, lectures = _activity_counts(
                attempt_row["difficulty"], attempt_row["engagement"], in_progress, rng
            )
            enrollment_rows.append(
                {
                    "student_id": student["student_id"],
                    "course_id": attempt_row["course_id"],
                    "grade": attempt_row["grade"],
                    "completed": int(attempt_row["completed"]),
                    "enrollment_date": enrolled_on,
                }
            )
            activity_rows.append(
                {
                    "student_id": student["student_id"],
                    "course_id": attempt_row["course_id"],
                    "time_spent": time_spent,
                    "lectures_watched": lectures,
                    "engagement_score": attempt_row["engagement"],
                }
            )

    enrollments = pd.DataFrame(enrollment_rows)
    enrollments.insert(0, "enrollment_id", [f"E{i:05d}" for i in range(1, len(enrollments) + 1)])
    activity = pd.DataFrame(activity_rows)
    activity.insert(0, "activity_id", [f"A{i:05d}" for i in range(1, len(activity) + 1)])
    return enrollments[ENROLLMENT_COLUMNS], activity[ACTIVITY_COLUMNS]


def learning_path_report(students: pd.DataFrame, enrollments: pd.DataFrame) -> dict[str, float | int]:
    """Summarize the planted relationships so they can be checked before mining."""
    passed = enrollments[
        (enrollments["completed"] == 1) & (enrollments["grade"].isin(config.PASSING_GRADES))
    ]
    baskets: dict[str, set[str]] = {}
    for row in passed.itertuples(index=False):
        baskets.setdefault(row.student_id, set()).add(row.course_id)

    def has_interest(raw: str, interest: str) -> bool:
        return interest in _split(raw)

    def rate(mask: pd.Series, predicate) -> float:
        ids = students.loc[mask, "student_id"]
        if len(ids) == 0:
            return float("nan")
        hits = sum(1 for student_id in ids if predicate(baskets.get(student_id, set())))
        return hits / len(ids)

    year2_plus = students["academic_level"].isin(["Year 2", "Year 3", "Year 4"])
    ai = students["interests"].map(lambda value: has_interest(value, "Artificial Intelligence"))
    cyber = students["interests"].map(lambda value: has_interest(value, "Cyber Security"))
    senior = students["academic_level"].isin(["Year 3", "Year 4"])

    both_math_prog = lambda basket: "C02" in basket and "C10" in basket
    ml = lambda basket: "C15" in basket
    prereqs_for_ml = lambda basket: {"C02", "C08", "C10"}.issubset(basket)
    cyber_course = lambda basket: "C23" in basket

    eligible_ids = {
        student_id for student_id, basket in baskets.items() if prereqs_for_ml(basket)
    }
    senior_ids = set(students.loc[senior, "student_id"])
    eligible_seniors = students["student_id"].isin(eligible_ids & senior_ids)

    return {
        "n_students": int(len(students)),
        "n_enrollments": int(len(enrollments)),
        "n_passed_enrollments": int(len(passed)),
        "completion_rate": round(float((enrollments["completed"] == 1).mean()), 3),
        "ai_python_stats_rate": round(rate(ai & year2_plus, both_math_prog), 3),
        "non_ai_python_stats_rate": round(rate(~ai & year2_plus, both_math_prog), 3),
        "ml_given_prereqs_senior": round(rate(eligible_seniors, ml), 3),
        "cyber_fundamentals_rate": round(rate(cyber & year2_plus, cyber_course), 3),
        "non_cyber_fundamentals_rate": round(rate(~cyber & year2_plus, cyber_course), 3),
    }


def _validate(students: pd.DataFrame, courses: pd.DataFrame, enrollments: pd.DataFrame, activity: pd.DataFrame) -> None:
    if not (config.N_ENROLLMENTS_MIN <= len(enrollments) <= config.N_ENROLLMENTS_MAX):
        raise RuntimeError(
            f"Enrollment count {len(enrollments)} is outside "
            f"{config.N_ENROLLMENTS_MIN}-{config.N_ENROLLMENTS_MAX}."
        )
    if students["student_id"].duplicated().any():
        raise RuntimeError("Duplicate student_id values.")
    if courses["course_id"].duplicated().any():
        raise RuntimeError("Duplicate course_id values.")
    if enrollments.duplicated(subset=["student_id", "course_id"]).any():
        raise RuntimeError("A student was enrolled in the same course twice.")
    unknown_students = set(enrollments["student_id"]) - set(students["student_id"])
    unknown_courses = set(enrollments["course_id"]) - set(courses["course_id"])
    if unknown_students or unknown_courses:
        raise RuntimeError("Enrollment foreign keys do not match students or courses.")
    if len(activity) != len(enrollments):
        raise RuntimeError("Learning activity must have one row per enrollment.")
    pairs_match = enrollments[["student_id", "course_id"]].reset_index(drop=True).equals(
        activity[["student_id", "course_id"]].reset_index(drop=True)
    )
    if not pairs_match:
        raise RuntimeError("Learning activity rows are not aligned with enrollments.")

    finished = enrollments["completed"] == 1
    if not enrollments.loc[finished, "grade"].isin([*config.PASSING_GRADES, config.FAILING_GRADE]).all():
        raise RuntimeError("Finished enrollments must use grades A–F.")
    if not (enrollments.loc[~finished, "grade"] == "").all():
        raise RuntimeError("In-progress enrollments must have a blank grade.")

    prereq_map = {
        row.course_id: _split(row.prerequisites)
        for row in courses.itertuples(index=False)
    }
    passed_rows = enrollments[
        (enrollments["completed"] == 1) & (enrollments["grade"].isin(config.PASSING_GRADES))
    ]
    passed_index: dict[str, dict[str, str]] = {}
    for row in passed_rows.itertuples(index=False):
        passed_index.setdefault(row.student_id, {})[row.course_id] = row.enrollment_date

    for row in enrollments.itertuples(index=False):
        for prerequisite in prereq_map[row.course_id]:
            passed_on = passed_index.get(row.student_id, {}).get(prerequisite)
            if passed_on is None or passed_on >= row.enrollment_date:
                raise RuntimeError(
                    f"{row.student_id} took {row.course_id} without an earlier pass in {prerequisite}."
                )


def generate_all(
    seed: int | None = None,
    output_dir: Path | None = None,
    write: bool = True,
) -> dict[str, pd.DataFrame]:
    """Generate all four tables. Writes CSVs when `write` is true."""
    rng = np.random.default_rng(config.RANDOM_SEED if seed is None else seed)
    students = generate_students(rng)
    courses = courses_frame()
    enrollments, activity = generate_enrollments_and_activity(students, rng)
    _validate(students, courses, enrollments, activity)

    frames = {
        "students": students,
        "courses": courses,
        "enrollments": enrollments,
        "activity": activity,
    }
    if write:
        destination = config.DATA_DIR if output_dir is None else Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        frames["students"].to_csv(destination / "students.csv", index=False)
        frames["courses"].to_csv(destination / "courses.csv", index=False)
        frames["enrollments"].to_csv(destination / "enrollments.csv", index=False)
        frames["activity"].to_csv(destination / "learning_activity.csv", index=False)
    return frames


def load_generated_dataset(data_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Read the four CSVs. Empty cells stay empty strings, not NaN."""
    directory = config.DATA_DIR if data_dir is None else Path(data_dir)
    files = {
        "students": directory / "students.csv",
        "courses": directory / "courses.csv",
        "enrollments": directory / "enrollments.csv",
        "activity": directory / "learning_activity.csv",
    }
    frames = {}
    for name, path in files.items():
        frame = pd.read_csv(path, keep_default_na=False)
        if "completed" in frame.columns:
            frame["completed"] = frame["completed"].astype(int)
        frames[name] = frame
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic course dataset.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--output-dir", type=Path, default=config.DATA_DIR)
    args = parser.parse_args()
    frames = generate_all(seed=args.seed, output_dir=args.output_dir, write=True)
    report = learning_path_report(frames["students"], frames["enrollments"])
    print(f"Wrote CSVs to {args.output_dir}")
    print(f"students={report['n_students']} courses={len(frames['courses'])} "
          f"enrollments={report['n_enrollments']} activity={len(frames['activity'])}")
    print(f"finished-attempt rate={report['completion_rate']}")
    print(
        "Year 2+ Python and Statistics | AI interest "
        f"{report['ai_python_stats_rate']} vs other interests {report['non_ai_python_stats_rate']}"
    )
    print(f"Machine Learning | passed prerequisites (Year 3-4) {report['ml_given_prereqs_senior']}")
    print(
        "Cybersecurity Fundamentals | cyber interest "
        f"{report['cyber_fundamentals_rate']} vs other interests {report['non_cyber_fundamentals_rate']}"
    )


if __name__ == "__main__":
    main()
