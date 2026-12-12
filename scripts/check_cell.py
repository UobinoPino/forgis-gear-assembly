"""The official check_cell.py with the address, token, port and cameras from .env. Moves nothing.

python scripts/fetch_examples.py      # once
python scripts/check_cell.py          # one line per part of the cell
python scripts/check_cell.py --save   # also keeps each camera's image in data/check/
"""

import importlib.util
import os
import sys

from forgis_team import DATA, ROOT, CellConfig

EXAMPLE = ROOT / "examples" / "cell_api" / "check_cell.py"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not EXAMPLE.is_file():
        print("examples/cell_api/check_cell.py missing: run  python scripts/fetch_examples.py  first")
        return 1
    cfg = CellConfig.load()
    spec = importlib.util.spec_from_file_location("check_cell", EXAMPLE)
    check_cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_cell)
    if "--save" in argv:
        (DATA / "check").mkdir(parents=True, exist_ok=True)
        os.chdir(DATA / "check")
    args = ["--host", cfg.host, "--token", cfg.token, "--port", str(cfg.port), "--cameras", *cfg.cameras, *argv]
    return check_cell.main(args)


if __name__ == "__main__":
    sys.exit(main())
