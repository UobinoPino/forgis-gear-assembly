"""Offline checks of the setup: the config reads .env, the environment wins, paths stay inside the repository."""

from pathlib import Path

import pytest

from forgis_team.config import ROOT, CellConfig, load_env


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_env_file_is_read_and_paths_are_relative_to_the_repo(tmp_path, monkeypatch):
    for key in ("CELL_HOST", "CELL_TOKEN", "CELL_PORT", "CELL_CAMERAS", "TEAM_KEY", "CELL_NAME"):
        monkeypatch.delenv(key, raising=False)
    env = write(
        tmp_path, '# comment\nCELL_NAME=UR12e_2\nCELL_HOST=10.0.0.20\nCELL_TOKEN="abc"\nCELL_CAMERAS=cam1 cam2\n'
    )
    cfg = CellConfig.load(env)
    assert (cfg.name, cfg.host, cfg.port, cfg.token, cfg.cameras) == (
        "UR12e_2",
        "10.0.0.20",
        5560,
        "abc",
        ("cam1", "cam2"),
    )
    assert cfg.team_key == ROOT / "secrets" / "team_key.json"


def test_environment_variables_win_over_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CELL_TOKEN", "from-terminal")
    assert load_env(write(tmp_path, "CELL_TOKEN=from-file\n"))["CELL_TOKEN"] == "from-terminal"


def test_missing_token_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv("CELL_TOKEN", raising=False)
    monkeypatch.delenv("CELL_HOST", raising=False)
    with pytest.raises(SystemExit, match="copy .env.example to .env"):
        CellConfig.load(write(tmp_path, "CELL_HOST=10.0.0.20\n"))


def test_cell_api_is_the_cells_version():
    from importlib.metadata import version

    assert version("cell-api") == "0.4.0"
