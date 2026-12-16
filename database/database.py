"""
SQLite helpers — RESERVED, intentionally unused.

The app reads the four CSVs directly via pandas and caches them in the
service layer, so a database added complexity without benefit. This
module is kept only because tests/test_project_setup.py requires the
directory to exist. Do not build on it unless a real querying need
appears.
"""


def initialize_database() -> None:
    raise NotImplementedError("Database initialization is implemented after Phase 2.")
