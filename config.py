"""
Central configuration for the Personalized Course Recommendation System.

All tunables live here so pages and algorithms do not hard-code academic
thresholds. Paths are resolved relative to this file so the project runs
on any machine (including Windows) without absolute paths.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / "recommender.db"

STUDENTS_CSV = DATA_DIR / "students.csv"
COURSES_CSV = DATA_DIR / "courses.csv"
ENROLLMENTS_CSV = DATA_DIR / "enrollments.csv"
LEARNING_ACTIVITY_CSV = DATA_DIR / "learning_activity.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# One seed for synthetic data generation and for evaluation splits.
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Synthetic dataset size (Phase 2)
# ---------------------------------------------------------------------------
N_STUDENTS = 400
N_COURSES = 40
N_ENROLLMENTS_MIN = 5000
N_ENROLLMENTS_MAX = 8000

# Academic labels shared by the generator, tests, and later mining phases.
ACADEMIC_LEVELS = ("Year 1", "Year 2", "Year 3", "Year 4")
DIFFICULTY_LEVELS = ("Beginner", "Intermediate", "Advanced")
# A finished attempt has a letter grade. A–D count as passed (prerequisite credit).
# F is a finished failure and does not unlock later courses.
PASSING_GRADES = ("A", "B", "C", "D")
FAILING_GRADE = "F"
# Multi-value CSV cells (interests, prerequisites, skills) use this separator.
MULTI_VALUE_SEPARATOR = ";"

# ---------------------------------------------------------------------------
# Association rule mining (Phases 4–5)
# ---------------------------------------------------------------------------
# Support: fraction of student transactions that contain an itemset.
# Start relatively low because course baskets are sparse (students take
# a handful of courses, not the full catalog).
DEFAULT_MIN_SUPPORT = 0.05

# Confidence: P(consequent | antecedent). Used when ranking rule-based
# recommendations.
DEFAULT_MIN_CONFIDENCE = 0.40

# Lift > 1 means the consequent is more likely given the antecedent than
# it is in the overall population.
DEFAULT_MIN_LIFT = 1.0

# ---------------------------------------------------------------------------
# Collaborative filtering (Phase 6)
# ---------------------------------------------------------------------------
CF_MIN_INTERACTIONS = 3  # skip students with too little history
CF_TOP_SIMILAR_STUDENTS = 15
CF_GRADE_SCALE = {
    "A": 4.0,
    "B": 3.0,
    "C": 2.0,
    "D": 1.0,
    "F": 0.0,
}

# ---------------------------------------------------------------------------
# Profile matching (Phase 7)
# ---------------------------------------------------------------------------
# Component weights sum to 1.0. Interest alignment is weighted highest because
# it is the dominant signal in the generated data (the simulator itself
# weights elective choices ~4:1 by interest vs major match). History-based
# components (performance, engagement) fall back to a neutral 0.5 for
# cold-start students so profile matching still works without a transcript.
PROFILE_WEIGHTS = {
    "interest_match": 0.35,
    "major_match": 0.20,
    "level_difficulty_fit": 0.20,
    "performance_fit": 0.15,
    "engagement_fit": 0.10,
}

# Difficulty ranks on a Beginner=1 / Intermediate=2 / Advanced=3 scale.
DIFFICULTY_RANK = {"Beginner": 1.0, "Intermediate": 2.0, "Advanced": 3.0}
# Expected difficulty per academic level, derived from ALLOWED_DIFFICULTY in
# data_generation (Year 1 -> Beginner only, Year 2 -> Beginner+Intermediate,
# Years 3-4 -> all three).
EXPECTED_DIFFICULTY_RANK = {
    "Year 1": 1.0,
    "Year 2": 1.5,
    "Year 3": 2.0,
    "Year 4": 2.0,
}
# Neutral component value when a signal is missing (no grades, no activity,
# empty interests/major).
PROFILE_NEUTRAL_SCORE = 0.5

# ---------------------------------------------------------------------------
# Hybrid recommender (Phase 8)
# ---------------------------------------------------------------------------
# Weights must sum to 1.0. They are mixing weights, not calibrated
# probabilities of student success.
HYBRID_WEIGHTS = {
    "collaborative_filtering": 0.40,
    "association_rules": 0.35,
    "profile_matching": 0.25,
}

TOP_N_RECOMMENDATIONS = 10

# ---------------------------------------------------------------------------
# Hybrid association-rule component (Phase 8)
# ---------------------------------------------------------------------------
# Apriori and FP-Growth produce identical rules, so only ONE miner runs.
# "apriori" is the default because it was measurably faster than mlxtend's
# fpgrowth on this dataset (see Phase 5 notes); both remain selectable.
HYBRID_RULE_MINER = "apriori"
# Rule mining for the hybrid engine uses a higher support than
# DEFAULT_MIN_SUPPORT: at 0.05 candidate generation does not finish in
# reasonable time, and the hybrid only needs the strongest associations.
HYBRID_ASSOCIATION_MIN_SUPPORT = 0.20
# Rules with larger antecedents are redundant for lookup (a smaller
# antecedent subset usually carries the same signal) and explode the index.
HYBRID_MAX_ANTECEDENT_SIZE = 3

# ---------------------------------------------------------------------------
# Evaluation (Phase 9)
# ---------------------------------------------------------------------------
EVAL_TEST_FRACTION = 0.20
EVAL_K_VALUES = (5, 10)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
APP_TITLE = "Personalized Course Recommendation System"
APP_SHORT_NAME = "CourseMate"
