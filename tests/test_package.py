"""Smoke tests: the package installs, imports, and its paths point inside the repo."""

import house_price
from house_price import config


def test_version_is_set() -> None:
    assert isinstance(house_price.__version__, str)
    assert house_price.__version__


def test_data_dirs_live_under_project_root() -> None:
    assert config.RAW_DATA_DIR.is_relative_to(config.DATA_DIR)
    assert config.INTERIM_DATA_DIR.is_relative_to(config.DATA_DIR)
    assert config.PROCESSED_DATA_DIR.is_relative_to(config.DATA_DIR)
    assert config.DATA_DIR.parent == config.PROJECT_ROOT
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()
