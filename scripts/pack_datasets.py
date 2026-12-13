"""Pack the datasets' images, labels and ground truth into one .tar each, for a GitHub release (not git).

    python scripts/pack_datasets.py --tag datasets-1                  # ../dataset_release/<name>.tar + datasets/manifest.json
    gh release create datasets-1 ../dataset_release/*.tar --title ... # then upload them (gh: the GitHub CLI)

Git keeps each dataset's README, yaml files and preview; its images/, labels/ and gt/ live in the release, and
scripts/get_datasets.py puts them back (datasets/manifest.json says which release, which files, their checksums).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from forgis_team.config import ROOT

DATASETS = ROOT / "datasets"
PARTS = ("images", "labels", "gt")  # what goes in the release; the rest of a dataset's folder stays in git


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the release's tag, e.g. datasets-1")
    ap.add_argument("--out", type=Path, default=ROOT.parent / "dataset_release", help="where the .tar files go")
    ap.add_argument("names", nargs="*", help="datasets to pack (default: every one with images)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.names or sorted(d.name for d in DATASETS.iterdir() if (d / "images").is_dir())
    manifest_path = DATASETS / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"datasets": {}}
    for name in names:
        files = sorted(
            f for part in PARTS if (DATASETS / name / part).is_dir() for f in (DATASETS / name / part).rglob("*")
            if f.is_file() and f.suffix != ".cache"
        )
        tar_path = args.out / f"{name}.tar"
        with tarfile.open(tar_path, "w") as tar:
            for f in files:
                tar.add(f, arcname=f.relative_to(DATASETS).as_posix())
        manifest["datasets"][name] = {
            "release": args.tag,
            "asset": tar_path.name,
            "files": len(files),
            "bytes": tar_path.stat().st_size,
            "sha256": sha256(tar_path),
        }
        print(f"{name}: {len(files)} files, {tar_path.stat().st_size / 1e6:.0f} MB")
    manifest["repo"] = "UobinoPino/forgis-gear-assembly"
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", newline="\n")
    print("wrote", manifest_path)


if __name__ == "__main__":
    main()
