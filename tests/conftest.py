"""Shared pytest fixtures."""

from pathlib import Path

import pytest

import config
from data_generation.generate_dataset import load_generated_dataset


@pytest.fixture
def project_root() -> Path:
    return config.PROJECT_ROOT


@pytest.fixture(scope="module")
def dataset() -> dict:
    """The four generated tables loaded from data/ once per test module.

    Keys match generate_all(): students, courses, enrollments, activity.
    Empty CSV cells stay empty strings (keep_default_na=False), so grade ""
    marks in-progress enrollments.
    """
    return load_generated_dataset()
