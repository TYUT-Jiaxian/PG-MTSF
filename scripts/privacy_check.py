from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".csv", ".xlsx", ".xls", ".parquet", ".feather", ".npy", ".npz",
    ".h5", ".hdf5", ".pkl", ".pickle", ".pt", ".pth", ".ckpt",
}
IGNORED_DIRECTORIES = {".git", ".venv", "__pycache__", ".pytest_cache"}


def main() -> int:
    violations = []
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or any(part in IGNORED_DIRECTORIES for part in path.parts):
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(path.relative_to(PROJECT_ROOT))
    if violations:
        print("Potential private/generated artifacts found:")
        for path in violations:
            print(f"  - {path}")
        return 1
    print("Privacy check passed: no data or checkpoint file types are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
