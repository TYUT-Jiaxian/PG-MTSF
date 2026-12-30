from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".csv", ".xlsx", ".xls", ".parquet", ".feather", ".npy", ".npz",
    ".h5", ".hdf5", ".pkl", ".pickle", ".pt", ".pth", ".ckpt",
}
IGNORED_DIRECTORIES = {".git", ".venv", "__pycache__", ".pytest_cache"}
ALLOWED_PUBLIC_TEST_DATA = {Path("PG-MTSF_synthetic_test.csv")}


def main() -> int:
    violations = []
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or any(part in IGNORED_DIRECTORIES for part in path.parts):
            continue
        relative = path.relative_to(PROJECT_ROOT)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES and relative not in ALLOWED_PUBLIC_TEST_DATA:
            violations.append(relative)
    if violations:
        print("Potential private/generated artifacts found:")
        for path in violations:
            print(f"  - {path}")
        return 1
    print("File-type check passed: only the explicitly allowed synthetic CSV is present; no other data or checkpoint file types were found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
