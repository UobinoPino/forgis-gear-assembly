"""The cell's settings: .env at the repository's root, overridden by environment variables of the same name.

Every path is relative to the repository, so the same code runs on every teammate's machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PREFIXES = ("CELL_", "TEAM_")


def load_env(path: Path | None = None) -> dict[str, str]:
    """KEY=value lines of .env (comments and blank lines skipped), then the environment's CELL_* and TEAM_*."""
    values: dict[str, str] = {}
    path = ROOT / ".env" if path is None else path
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    values.update({k: v for k, v in os.environ.items() if k.startswith(PREFIXES)})
    return values


@dataclass(frozen=True)
class CellConfig:
    name: str
    host: str
    port: int
    token: str
    cameras: tuple[str, ...]
    team_key: Path

    @classmethod
    def load(cls, path: Path | None = None) -> CellConfig:
        env = load_env(path)
        missing = [k for k in ("CELL_HOST", "CELL_TOKEN") if not env.get(k)]
        if missing:
            where = ROOT / ".env" if path is None else path
            raise SystemExit(f"{', '.join(missing)} missing: copy .env.example to .env and fill it in ({where})")
        key = Path(env.get("TEAM_KEY", "secrets/team_key.json")).expanduser()
        return cls(
            name=env.get("CELL_NAME", ""),
            host=env["CELL_HOST"],
            port=int(env.get("CELL_PORT", "5560")),
            token=env["CELL_TOKEN"],
            cameras=tuple(env.get("CELL_CAMERAS", "cam1 cam2").split()),
            team_key=key if key.is_absolute() else ROOT / key,
        )

    def connect(self, timeout_s: float = 15.0):
        """A cell_api.Cell on this cell's gateway."""
        from cell_api import Cell

        return Cell(self.host, self.token, port=self.port, timeout_s=timeout_s)
