"""
Course catalog and learning tracks.

This file is the ground truth of the synthetic university. Students do not
pick courses uniformly at random. Each interest follows an ordered track
whose prerequisites match the catalog. Association-rule mining (Phase 4)
should be able to recover those tracks — for example Python + Statistics
leading to Machine Learning, and networks leading to cybersecurity courses.
"""

from dataclasses import dataclass

import config

# Anchor IDs used by the generator and by tests. Keeping them named makes the
# learning-path checks readable in the oral defense.
PYTHON_ID = "C02"
LINEAR_ALGEBRA_ID = "C08"
STATISTICS_ID = "C10"
MACHINE_LEARNING_ID = "C15"
CYBER_FUNDAMENTALS_ID = "C23"
ETHICAL_HACKING_ID = "C25"


@dataclass(frozen=True)
class Course:
    course_id: str
    course_name: str
    category: str
    difficulty: str
    prerequisites: tuple[str, ...]
    skills: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class Track:
    """Ordered core courses, then optional branch courses taken after the core."""

    core: tuple[str, ...]
    branches: tuple[str, ...]


def _course(
    course_id: str,
    course_name: str,
    category: str,
    difficulty: str,
    prerequisites: tuple[str, ...],
    skills: tuple[str, ...],
    description: str,
) -> Course:
    return Course(
        course_id, course_name, category, difficulty, prerequisites, skills, description
    )


COURSES: tuple[Course, ...] = (
    _course("C01", "Introduction to Programming", "Programming", "Beginner", (),
            ("problem solving", "program structure"),
            "First programming course covering variables, control flow, and small programs."),
    _course("C02", "Python Programming", "Programming", "Beginner", ("C01",),
            ("Python", "scripting"),
            "Practical Python for students who already know basic programming."),
    _course("C03", "Data Structures", "Programming", "Intermediate", ("C02",),
            ("lists and trees", "algorithmic thinking"),
            "Core data structures and how to choose them for a problem."),
    _course("C04", "Algorithm Design", "Programming", "Intermediate", ("C03",),
            ("complexity", "algorithm design"),
            "Design and analysis of common algorithms, including sorting and search."),
    _course("C05", "Object-Oriented Programming", "Programming", "Intermediate", ("C02",),
            ("object-oriented design", "modular code"),
            "Classes, objects, and how to structure larger programs."),
    _course("C06", "Discrete Mathematics", "Mathematics", "Beginner", (),
            ("logic", "sets and relations"),
            "Logic, sets, and counting used throughout computing courses."),
    _course("C07", "Calculus", "Mathematics", "Beginner", (),
            ("derivatives", "integrals"),
            "Single-variable calculus for science and engineering students."),
    _course("C08", "Linear Algebra", "Mathematics", "Intermediate", ("C07",),
            ("vectors", "matrices"),
            "Vectors, matrices, and linear systems used in data and graphics."),
    _course("C09", "Probability", "Mathematics", "Intermediate", ("C07",),
            ("probability models", "random variables"),
            "Probability models and random variables as a base for statistics."),
    _course("C10", "Statistics", "Mathematics", "Intermediate", ("C09",),
            ("inference", "hypothesis testing"),
            "Estimation, hypothesis tests, and interpreting data."),
    _course("C11", "Data Analysis with Python", "Data Science", "Intermediate", ("C02", "C10"),
            ("pandas", "exploratory analysis"),
            "Cleaning and exploring tabular data with Python."),
    _course("C12", "Data Visualization", "Data Science", "Beginner", ("C02",),
            ("charts", "visual storytelling"),
            "Choosing and building charts that communicate a result clearly."),
    _course("C13", "Database Fundamentals", "Databases", "Intermediate", ("C01",),
            ("SQL", "relational modeling"),
            "Relational modeling and SQL queries against a normalized schema."),
    _course("C14", "Advanced Database Systems", "Databases", "Advanced", ("C13",),
            ("indexing", "transactions"),
            "Indexes, query plans, and transactions beyond introductory SQL."),
    _course("C15", "Machine Learning", "Artificial Intelligence", "Advanced", ("C02", "C08", "C10"),
            ("supervised learning", "model evaluation"),
            "Supervised learning methods and how to evaluate them honestly."),
    _course("C16", "Deep Learning", "Artificial Intelligence", "Advanced", ("C15",),
            ("neural networks", "representation learning"),
            "Neural networks for students who have completed machine learning."),
    _course("C17", "Natural Language Processing", "Artificial Intelligence", "Advanced", ("C15",),
            ("text processing", "language models"),
            "Methods for working with text, from features to neural models."),
    _course("C18", "Computer Vision", "Artificial Intelligence", "Advanced", ("C15", "C08"),
            ("image features", "visual models"),
            "Image representation and models for visual recognition tasks."),
    _course("C19", "Data Mining", "Data Science", "Advanced", ("C11", "C10"),
            ("clustering", "association rules"),
            "Finding patterns in data, including clustering and frequent itemsets."),
    _course("C20", "Big Data Analytics", "Data Science", "Advanced", ("C11", "C13"),
            ("distributed data", "scalable analytics"),
            "Working with data that no longer fits a single workstation."),
    _course("C21", "Computer Networks", "Cyber Security", "Intermediate", ("C01",),
            ("TCP/IP", "network protocols"),
            "How computers communicate, from links up to application protocols."),
    _course("C22", "Operating Systems", "Software Engineering", "Intermediate", ("C03",),
            ("processes", "memory management"),
            "Processes, memory, and the services an operating system provides."),
    _course("C23", "Cybersecurity Fundamentals", "Cyber Security", "Intermediate", ("C21",),
            ("threats", "security principles"),
            "Core security goals, common attacks, and basic defenses."),
    _course("C24", "Cryptography", "Cyber Security", "Advanced", ("C06", "C23"),
            ("encryption", "cryptographic protocols"),
            "Classical and modern cryptographic tools and what they do not guarantee."),
    _course("C25", "Ethical Hacking", "Cyber Security", "Advanced", ("C23", "C21"),
            ("penetration testing", "vulnerability analysis"),
            "Authorized testing methods for finding and reporting weaknesses."),
    _course("C26", "Network Security", "Cyber Security", "Advanced", ("C23", "C21"),
            ("firewalls", "intrusion detection"),
            "Protecting networks with filtering, monitoring, and secure design."),
    _course("C27", "Web Development Fundamentals", "Web Development", "Beginner", ("C01",),
            ("HTML", "CSS"),
            "Structure and presentation of web pages for beginning developers."),
    _course("C28", "JavaScript Programming", "Web Development", "Intermediate", ("C27",),
            ("JavaScript", "DOM scripting"),
            "Client-side programming and interaction in the browser."),
    _course("C29", "Backend Web Development", "Web Development", "Intermediate", ("C02", "C13", "C28"),
            ("APIs", "server-side programming"),
            "Building server endpoints that store data and serve a web client."),
    _course("C30", "Full Stack Development", "Web Development", "Advanced", ("C29",),
            ("full-stack applications", "deployment"),
            "Combining interface, API, and database into one deployed application."),
    _course("C31", "Software Engineering", "Software Engineering", "Intermediate", ("C05",),
            ("software process", "testing"),
            "Requirements, design, testing, and working in a development team."),
    _course("C32", "Software Project Management", "Software Engineering", "Intermediate", ("C31",),
            ("agile planning", "project estimation"),
            "Planning and tracking a software project with a small team."),
    _course("C33", "Cloud Computing", "Software Engineering", "Advanced", ("C21", "C22"),
            ("cloud services", "deployment"),
            "Running applications on cloud infrastructure and managed services."),
    _course("C34", "Mobile Application Development", "Web Development", "Intermediate", ("C05",),
            ("mobile interfaces", "app structure"),
            "Building a mobile client with a clear application structure."),
    _course("C35", "Business Analytics", "Business", "Intermediate", ("C10",),
            ("KPIs", "analytical dashboards"),
            "Using data to answer operational questions in an organization."),
    _course("C36", "Digital Marketing Analytics", "Business", "Beginner", (),
            ("campaign metrics", "audience analysis"),
            "Measuring digital campaigns and reading marketing metrics."),
    _course("C37", "Information Systems", "Business", "Beginner", (),
            ("business processes", "information systems"),
            "How organizations use information systems to run their work."),
    _course("C38", "AI Ethics and Society", "Artificial Intelligence", "Beginner", (),
            ("responsible AI", "social impact"),
            "Social and ethical questions raised by data-driven systems."),
    _course("C39", "Computer Architecture", "Software Engineering", "Intermediate", ("C01",),
            ("instruction sets", "hardware organization"),
            "How hardware executes programs, from instructions to memory."),
    _course("C40", "Capstone Project", "Software Engineering", "Advanced", ("C31",),
            ("system integration", "technical presentation"),
            "A team project that integrates earlier coursework into one system."),
)


MAJORS: tuple[str, ...] = (
    "Computer Science",
    "Data Science",
    "Cyber Security",
    "Software Engineering",
    "Information Systems",
)

MAJOR_WEIGHTS: dict[str, float] = {
    "Computer Science": 0.28,
    "Data Science": 0.22,
    "Cyber Security": 0.18,
    "Software Engineering": 0.18,
    "Information Systems": 0.14,
}

INTERESTS: tuple[str, ...] = (
    "Artificial Intelligence",
    "Data Science",
    "Cyber Security",
    "Web Development",
    "Software Engineering",
    "Databases",
    "Business Analytics",
    "Mathematics",
)

# Primary interest is drawn from the major so the major and the transcript agree.
MAJOR_PRIMARY_INTERESTS: dict[str, tuple[str, ...]] = {
    "Computer Science": ("Artificial Intelligence", "Software Engineering", "Mathematics", "Databases"),
    "Data Science": ("Data Science", "Artificial Intelligence", "Mathematics"),
    "Cyber Security": ("Cyber Security", "Software Engineering"),
    "Software Engineering": ("Software Engineering", "Web Development", "Databases"),
    "Information Systems": ("Business Analytics", "Databases", "Web Development"),
}

MAJOR_PRIMARY_WEIGHTS: dict[str, tuple[float, ...]] = {
    "Computer Science": (0.46, 0.28, 0.14, 0.12),
    "Data Science": (0.55, 0.30, 0.15),
    "Cyber Security": (0.82, 0.18),
    "Software Engineering": (0.50, 0.30, 0.20),
    "Information Systems": (0.50, 0.30, 0.20),
}

# Used when scoring grades and elective choices. A course "matches" a student
# when its category sits in the set for one of the student's interests.
INTEREST_CATEGORIES: dict[str, frozenset[str]] = {
    "Artificial Intelligence": frozenset({"Artificial Intelligence", "Data Science", "Mathematics", "Programming"}),
    "Data Science": frozenset({"Data Science", "Mathematics", "Databases", "Artificial Intelligence"}),
    "Cyber Security": frozenset({"Cyber Security", "Software Engineering", "Programming"}),
    "Web Development": frozenset({"Web Development", "Databases", "Programming"}),
    "Software Engineering": frozenset({"Software Engineering", "Programming", "Web Development"}),
    "Databases": frozenset({"Databases", "Data Science", "Software Engineering"}),
    "Business Analytics": frozenset({"Business", "Data Science", "Databases"}),
    "Mathematics": frozenset({"Mathematics", "Data Science", "Artificial Intelligence"}),
}

MAJOR_CATEGORIES: dict[str, frozenset[str]] = {
    "Computer Science": frozenset({"Programming", "Mathematics", "Artificial Intelligence", "Software Engineering"}),
    "Data Science": frozenset({"Data Science", "Mathematics", "Artificial Intelligence", "Databases"}),
    "Cyber Security": frozenset({"Cyber Security", "Software Engineering", "Programming"}),
    "Software Engineering": frozenset({"Software Engineering", "Programming", "Web Development", "Databases"}),
    "Information Systems": frozenset({"Business", "Databases", "Web Development"}),
}

# Core lists are topological: every prerequisite appears earlier in the core.
# Branches are optional courses whose prerequisites are all in the core.
TRACKS: dict[str, Track] = {
    "Artificial Intelligence": Track(
        core=("C01", "C02", "C07", "C38", "C09", "C08", "C10", "C12", "C11", "C15"),
        branches=("C16", "C17", "C18", "C19"),
    ),
    "Data Science": Track(
        core=("C01", "C02", "C07", "C09", "C08", "C10", "C12", "C13", "C11", "C35", "C15", "C19"),
        branches=("C20", "C16", "C14", "C38"),
    ),
    "Cyber Security": Track(
        core=("C01", "C02", "C06", "C03", "C21", "C22", "C23", "C39", "C25"),
        branches=("C24", "C26", "C33", "C04"),
    ),
    "Web Development": Track(
        core=("C01", "C27", "C02", "C05", "C13", "C28", "C29", "C12"),
        branches=("C30", "C34", "C14", "C31"),
    ),
    "Software Engineering": Track(
        core=("C01", "C02", "C03", "C05", "C04", "C21", "C22", "C31", "C13", "C32", "C39"),
        branches=("C33", "C40", "C34", "C14"),
    ),
    "Databases": Track(
        core=("C01", "C02", "C13", "C05", "C03", "C31", "C14"),
        branches=("C04", "C32", "C34", "C22"),
    ),
    "Business Analytics": Track(
        core=("C37", "C36", "C01", "C02", "C07", "C09", "C10", "C13", "C12", "C35"),
        branches=("C11", "C14", "C38"),
    ),
    "Mathematics": Track(
        core=("C06", "C07", "C08", "C09", "C10", "C01", "C02", "C03", "C12"),
        branches=("C11", "C04", "C38"),
    ),
}

FIRST_NAMES: tuple[str, ...] = (
    "Adam", "Aisha", "Omar", "Layla", "Youssef", "Mariam", "Hassan", "Nour",
    "Karim", "Salma", "Tariq", "Hana", "Bilal", "Farah", "Rami", "Dina",
    "Sami", "Leila", "Nadia", "Ibrahim", "Yara", "Malik", "Sara", "Ziad",
    "Amira", "Jonah", "Elena", "Lucas", "Maya", "Noah", "Priya", "Sofia",
    "Ethan", "Chloe", "Daniel", "Ava", "Leo", "Nora", "Hugo", "Mina",
)

LAST_NAMES: tuple[str, ...] = (
    "Hassan", "Farouk", "Nasser", "Ibrahim", "Saleh", "Karim", "Mansour", "Haddad",
    "Rahman", "Aziz", "Khalil", "Darwish", "Sabry", "Fouad", "Amin", "Zaki",
    "Bennett", "Carter", "Nguyen", "Patel", "Rossi", "Keller", "Silva", "Novak",
    "Okeke", "Diallo", "Moreau", "Costa", "Petrov", "Almeida",
)

BY_ID: dict[str, Course] = {course.course_id: course for course in COURSES}

# How likely an eligible student is to add Machine Learning when it was not
# already on their core track. AI and Data Science students meet it inside
# the track; this probability covers everyone else who has the prerequisites.
ML_TAKE_PROBABILITY = {
    "Artificial Intelligence": 0.92,
    "Data Science": 0.92,
    "Mathematics": 0.45,
    "default": 0.18,
}


def categories_for_interests(interests: list[str]) -> set[str]:
    categories: set[str] = set()
    for interest in interests:
        categories.update(INTEREST_CATEGORIES.get(interest, ()))
    return categories


def machine_learning_probability(interests: list[str]) -> float:
    """Probability of enrolling in Machine Learning once its prerequisites are passed."""
    if "Artificial Intelligence" in interests or "Data Science" in interests:
        return ML_TAKE_PROBABILITY["Artificial Intelligence"]
    if "Mathematics" in interests:
        return ML_TAKE_PROBABILITY["Mathematics"]
    return ML_TAKE_PROBABILITY["default"]


def assert_catalog_is_consistent() -> None:
    """Fail fast if the catalog could not generate a legal learning path."""
    ids = [course.course_id for course in COURSES]
    assert len(ids) == len(set(ids)) == config.N_COURSES
    assert set(ids) == {f"C{i:02d}" for i in range(1, config.N_COURSES + 1)}

    for course in COURSES:
        assert course.difficulty in config.DIFFICULTY_LEVELS
        assert course.category
        assert course.skills
        for prerequisite in course.prerequisites:
            assert prerequisite in BY_ID
            assert prerequisite != course.course_id

    # Prerequisite graph must be acyclic (a student can never be stuck in a loop).
    visiting: set[str] = set()
    visited: set[str] = set()

    def walk(course_id: str) -> None:
        if course_id in visited:
            return
        if course_id in visiting:
            raise AssertionError(f"Prerequisite cycle at {course_id}")
        visiting.add(course_id)
        for prerequisite in BY_ID[course_id].prerequisites:
            walk(prerequisite)
        visiting.remove(course_id)
        visited.add(course_id)

    for course_id in BY_ID:
        walk(course_id)

    assert abs(sum(MAJOR_WEIGHTS.values()) - 1.0) < 1e-9
    assert set(TRACKS) == set(INTERESTS)
    for major, pool in MAJOR_PRIMARY_INTERESTS.items():
        assert major in MAJOR_WEIGHTS
        assert len(pool) == len(MAJOR_PRIMARY_WEIGHTS[major])
        assert abs(sum(MAJOR_PRIMARY_WEIGHTS[major]) - 1.0) < 1e-9
        for interest in pool:
            assert interest in TRACKS

    for interest, track in TRACKS.items():
        seen: set[str] = set()
        for course_id in track.core:
            course = BY_ID[course_id]
            missing = set(course.prerequisites) - seen
            assert not missing, f"{interest} core: {course_id} missing {missing}"
            seen.add(course_id)
        for course_id in track.branches:
            course = BY_ID[course_id]
            missing = set(course.prerequisites) - seen
            assert not missing, f"{interest} branch: {course_id} missing {missing}"

    assert len(FIRST_NAMES) * len(LAST_NAMES) >= config.N_STUDENTS


assert_catalog_is_consistent()
