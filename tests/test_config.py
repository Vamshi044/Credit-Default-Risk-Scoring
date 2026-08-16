"""Tests for configuration loading and path resolution.

The config layer is load-bearing: a silently wrong ``data_root`` sends the
feature build to an empty directory, and a silently ignored override means an
experiment ran with parameters nobody intended.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import Config, _deep_merge, load_config


@pytest.fixture
def base_config(tmp_path: Path) -> Path:
    payload = {
        "project": {"name": "test-project", "version": "0.0.1"},
        "seed": 7,
        "paths": {"data_root": "data", "raw": "data/raw", "models": "models"},
        "business": {"margin_rate": 0.12, "recovery_rate": 0.30},
        "models": {"lightgbm": {"n_jobs": 4, "learning_rate": 0.02}},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_dotted_access(base_config):
    cfg = load_config(base_config)
    assert cfg["project.name"] == "test-project"
    assert cfg["business.margin_rate"] == 0.12
    assert cfg["models.lightgbm.n_jobs"] == 4


def test_plain_key_access_still_works(base_config):
    cfg = load_config(base_config)
    assert cfg["seed"] == 7
    assert isinstance(cfg["business"], Config)


def test_get_returns_default_for_missing_path(base_config):
    cfg = load_config(base_config)
    assert cfg.get("business.does_not_exist") is None
    assert cfg.get("nope.nope.nope", "fallback") == "fallback"
    assert cfg.get("business.margin_rate", 999) == 0.12


def test_missing_key_raises_on_bracket_access(base_config):
    cfg = load_config(base_config)
    with pytest.raises(KeyError):
        _ = cfg["business.nonexistent"]


def test_paths_are_absolute(base_config):
    cfg = load_config(base_config)
    for key in ("data_root", "raw", "models"):
        assert Path(cfg[f"paths.{key}"]).is_absolute(), key


def test_relative_data_paths_are_anchored_under_data_root(tmp_path):
    """Pointing data_root at another drive must move raw/interim/processed
    with it - that is the whole reason the indirection exists."""
    payload = {
        "paths": {
            "data_root": str(tmp_path / "elsewhere"),
            "raw": "data/raw",
            "interim": "data/interim",
            "processed": "data/processed",
        }
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    cfg = load_config(path)
    root = Path(cfg["paths.data_root"])
    assert Path(cfg["paths.raw"]) == root / "raw"
    assert Path(cfg["paths.interim"]) == root / "interim"
    assert Path(cfg["paths.processed"]) == root / "processed"


def test_absolute_data_path_is_respected_verbatim(tmp_path):
    explicit = tmp_path / "somewhere" / "custom_raw"
    payload = {"paths": {"data_root": str(tmp_path / "root"), "raw": str(explicit)}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    cfg = load_config(path)
    assert Path(cfg["paths.raw"]) == explicit


def test_env_override_applies_and_is_type_coerced(base_config, monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUSINESS__MARGIN_RATE", "0.09")
    monkeypatch.setenv("CREDIT_RISK_SEED", "123")
    cfg = load_config(base_config)
    assert cfg["business.margin_rate"] == 0.09
    assert isinstance(cfg["business.margin_rate"], float)
    assert cfg["seed"] == 123
    assert isinstance(cfg["seed"], int)


def test_env_override_reaches_nested_keys(base_config, monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_MODELS__LIGHTGBM__N_JOBS", "16")
    cfg = load_config(base_config)
    assert cfg["models.lightgbm.n_jobs"] == 16
    # Siblings must be untouched by the override.
    assert cfg["models.lightgbm.learning_rate"] == 0.02


def test_env_override_can_create_a_new_key(base_config, monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_BUSINESS__NEW_PARAM", "true")
    cfg = load_config(base_config)
    assert cfg["business.new_param"] is True


def test_explicit_path_skips_the_local_override(base_config):
    """Passing a path loads exactly that file, so tests never pick up the
    developer's gitignored local.yaml."""
    cfg = load_config(base_config)
    assert cfg["project.name"] == "test-project"


def test_deep_merge_is_recursive_and_non_mutating():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    override = {"a": {"y": 20, "z": 30}}
    merged = _deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "b": 3}
    assert base == {"a": {"x": 1, "y": 2}, "b": 3}


def test_repository_config_is_valid_and_complete():
    """The committed config must contain every key the code reads."""
    cfg = load_config()
    required = [
        "project.name", "project.feature_version", "seed",
        "data.target", "data.primary_key", "data.files.application_train",
        "split.test_size", "split.calib_size", "split.valid_size",
        "business.margin_rate", "business.ead_fraction", "business.recovery_rate",
        "business.origination_cost", "business.rejection_cost", "business.max_bad_rate",
        "calibration.methods", "calibration.n_bins",
        "monitoring.psi.warning_threshold", "monitoring.psi.critical_threshold",
        "explainability.n_reason_codes", "api.model_artifact",
    ]
    for key in required:
        assert cfg.get(key) is not None, f"missing config key: {key}"


def test_split_fractions_are_sane():
    cfg = load_config()
    for key in ("test_size", "calib_size", "valid_size"):
        value = cfg[f"split.{key}"]
        assert 0 < value < 1, key
    # After the test split is removed, calib and valid are taken from what is
    # left; together they must not consume the entire remainder.
    assert cfg["split.calib_size"] + cfg["split.valid_size"] < 1.0
