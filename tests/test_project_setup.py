"""Phase 1 checks: folders, config, and hybrid weights."""

import config
from utils.helpers import data_files_exist, project_root


REQUIRED_DIRECTORIES = (
    "data",
    "database",
    "data_generation",
    "preprocessing",
    "algorithms",
    "evaluation",
    "pages",
    "utils",
    "services",
    "tests",
    "assets",
)

REQUIRED_ALGORITHM_MODULES = (
    "algorithms/apriori.py",
    "algorithms/fp_growth.py",
    "algorithms/collaborative_filtering.py",
    "algorithms/profile_matching.py",
    "algorithms/hybrid_recommender.py",
)


def test_project_root_contains_app():
    assert (project_root() / "app.py").is_file()


def test_required_directories_exist():
    root = project_root()
    missing = [name for name in REQUIRED_DIRECTORIES if not (root / name).is_dir()]
    assert missing == [], f"Missing directories: {missing}"


def test_algorithm_placeholders_exist():
    root = project_root()
    missing = [path for path in REQUIRED_ALGORITHM_MODULES if not (root / path).is_file()]
    assert missing == [], f"Missing algorithm modules: {missing}"


def test_hybrid_weights_sum_to_one():
    total = sum(config.HYBRID_WEIGHTS.values())
    assert abs(total - 1.0) < 1e-9


def test_paths_are_inside_project():
    assert config.DATA_DIR.is_relative_to(config.PROJECT_ROOT)
    assert config.DATABASE_PATH.is_relative_to(config.PROJECT_ROOT)


def test_data_directory_exists_without_requiring_csvs():
    """Phase 1 ships an empty data folder; CSVs arrive in Phase 2."""
    assert (project_root() / "data").is_dir()
    # Helper must be callable even when files are missing.
    assert isinstance(data_files_exist(), bool)
