"""Download the datasets' images, labels and ground truth from the GitHub release and unpack them into datasets/.

    python scripts/get_datasets.py                            # every dataset in datasets/manifest.json
    python scripts/get_datasets.py real_paste_v2 real_ortho_v3_val

The repository is private: with the GitHub CLI logged in (gh auth login) it uses gh; else a token with access to it
in GITHUB_TOKEN (on Brev: `read -s GITHUB_TOKEN && export GITHUB_TOKEN`, then paste it: it is not shown). A dataset
whose files are all there already is skipped (--force to fetch it again). Checksums are checked before unpacking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
PARTS = ("images", "labels", "gt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def present(name: str) -> int:
    return sum(
        1 for p in PARTS if (DATASETS / name / p).is_dir() for f in (DATASETS / name / p).rglob("*")
        if f.is_file() and f.suffix != ".cache"
    )


def gh_ready() -> bool:
    gh = shutil.which("gh")
    return bool(gh) and subprocess.run([gh, "auth", "status"], capture_output=True).returncode == 0


def download(repo: str, tag: str, asset: str, dest: Path) -> None:
    if gh_ready():
        subprocess.run(["gh", "release", "download", tag, "-R", repo, "-p", asset, "-D", str(dest), "--clobber"], check=True)
        return
    import requests  # comes with ultralytics

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        raise SystemExit("no gh login and no GITHUB_TOKEN: the repository is private")
    api = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    rel = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=api, timeout=60)
    rel.raise_for_status()
    found = [a for a in rel.json()["assets"] if a["name"] == asset]
    if not found:
        raise SystemExit(f"{asset} is not in release {tag}")
    # the asset's URL redirects to storage that must not get the token: requests drops it on the redirect
    with requests.get(
        found[0]["url"], headers={**api, "Accept": "application/octet-stream"}, stream=True, timeout=600
    ) as r:
        r.raise_for_status()
        with (dest / asset).open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def unpack(tar_path: Path) -> None:
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():  # only plain files under datasets/<name>/
            p = Path(m.name)
            if not m.isfile() or p.is_absolute() or ".." in p.parts or len(p.parts) < 3 or p.parts[1] not in PARTS:
                raise SystemExit(f"unexpected entry in {tar_path.name}: {m.name}")
        tar.extractall(DATASETS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", help="datasets to get (default: all)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    manifest = json.loads((DATASETS / "manifest.json").read_text())
    names = args.names or sorted(manifest["datasets"])
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            d = manifest["datasets"].get(name)
            if d is None:
                raise SystemExit(f"{name}: not in datasets/manifest.json")
            if not args.force and present(name) >= d["files"]:
                print(f"{name}: there already ({d['files']} files)")
                continue
            print(f"{name}: downloading {d['bytes'] / 1e6:.0f} MB from release {d['release']} ...", flush=True)
            download(manifest["repo"], d["release"], d["asset"], Path(tmp))
            tar_path = Path(tmp) / d["asset"]
            if sha256(tar_path) != d["sha256"]:
                raise SystemExit(f"{name}: checksum mismatch")
            unpack(tar_path)
            tar_path.unlink()
            print(f"{name}: {present(name)} files")


if __name__ == "__main__":
    main()
