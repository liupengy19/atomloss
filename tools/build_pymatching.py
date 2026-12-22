# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "build==1.4.0",
#     "cmake==3.31.10",
#     "ninja==1.13.2",
#     "setuptools==80.10.2",
#     "wheel==0.48.0",
# ]
# ///
"""Build the optional PyMatching wheel without changing the project environment.

    uv run --script tools/build_pymatching.py

The compiler, git and uv must be on PATH. The default output goes to scratch/wheels.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / "pymatching" / "pymatching-2.4.0.patch"
# Exact revisions requested by the upstream CMakeLists.txt.
STIM = "1320ad7eac7de34d2e9c70daa44fbc6d84174450"
GTEST = "release-1.12.1"


def extract(directory: Path, name: str, url: str, sha256: str) -> Path:
    """Check the archive before unpacking into a private build directory."""
    archive = directory / f"{name}.tar.gz"
    with urllib.request.urlopen(url, timeout=120) as source, archive.open("wb") as target:
        shutil.copyfileobj(source, target)
    with archive.open("rb") as contents:
        if hashlib.file_digest(contents, "sha256").hexdigest() != sha256:
            raise ValueError(f"Checksum mismatch for {name}")
    with tarfile.open(archive) as tar:
        tar.extractall(directory / name, filter="data")
    (tree,) = (directory / name).iterdir()
    return tree


def build(work: Path, out: Path, jobs: int) -> Path:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (pm,) = (pkg for pkg in lock["package"] if pkg["name"] == "pymatching")
    if pm["version"] != "2.4.0":
        raise ValueError("This patch requires the PyMatching 2.4.0 source distribution")
    sdist = pm["sdist"]
    src = extract(work, "pymatching", sdist["url"], sdist["hash"].removeprefix("sha256:"))
    subprocess.run(["git", "apply", "--check", PATCH], cwd=src, check=True)
    subprocess.run(["git", "apply", PATCH], cwd=src, check=True)
    stim = extract(
        work,
        "stim",
        f"https://codeload.github.com/quantumlib/Stim/tar.gz/{STIM}",
        "5c1cb841d465e3a60787ff91ea20e984276ed39ac9cdfebf64086a37311aebc0",
    )
    gtest = extract(
        work,
        "googletest",
        f"https://codeload.github.com/google/googletest/tar.gz/refs/tags/{GTEST}",
        "81964fe578e9bd7c94dfdb09c8e4d6e6759e19967e397dbea48d1c10e45d0df2",
    )
    # Upstream setup.py splits CMAKE_ARGS at spaces. FetchContent must use the
    # verified archives, including when a system copy of a dependency exists.
    if " " in str(work):
        raise ValueError("Set TMPDIR to a directory without spaces")
    env = os.environ.copy()
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(jobs)
    env["CMAKE_ARGS"] = " ".join(
        [
            f"-DFETCHCONTENT_SOURCE_DIR_STIM={stim}",
            f"-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST={gtest}",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
            "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF",
            "-DCMAKE_CXX_SCAN_FOR_MODULES=OFF",
        ]
    )
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--wheel"],
        cwd=src,
        env=env,
        check=True,
    )
    (wheel,) = (src / "dist").glob("pymatching-2.4.0+atomloss.1-*.whl")
    out.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(wheel, out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "scratch" / "wheels")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    with tempfile.TemporaryDirectory(prefix="atomloss-pymatching-") as tmp:
        wheel = build(Path(tmp).resolve(), args.out, args.jobs)
    print(f"Built {wheel}")


if __name__ == "__main__":
    main()
