"""Generate the public, deterministic PG-MTSF test dataset.

The generated values are mathematical test fixtures. They are not copied from
or fitted to any station observations.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "PG-MTSF_synthetic_test.csv"
INTERVAL_MINUTES = 30
STEPS_PER_DAY = 24 * 60 // INTERVAL_MINUTES


def main() -> None:
    start = datetime(2024, 1, 1, 0, 0, 0)
    fieldnames = ["date", "zq", "zh", "q", "e1", "e2", "e3", "e4"]
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(1200):
            phase = 2.0 * math.pi * index / STEPS_PER_DAY
            slow = 2.0 * math.pi * index / (7 * STEPS_PER_DAY)
            upstream = 12.00 + 0.16 * math.sin(phase) + 0.05 * math.sin(slow)
            downstream = 11.25 + 0.08 * math.sin(phase - 0.35) + 0.03 * math.cos(slow)
            discharge = 155.0 + 24.0 * math.sin(phase - 0.2) + 8.0 * math.sin(slow)
            target = 640.0 + 75.0 * math.sin(phase - 0.45) + 22.0 * math.sin(slow)
            values = {
                "date": (start + timedelta(minutes=INTERVAL_MINUTES * index)).isoformat(sep=" "),
                "zq": f"{upstream:.6f}",
                "zh": f"{downstream:.6f}",
                "q": f"{discharge:.6f}",
                "e1": f"{target + 18.0 * math.sin(phase + 0.15):.6f}",
                "e2": f"{target - 12.0 * math.cos(phase):.6f}",
                "e3": f"{target + 9.0 * math.sin(phase - 0.25):.6f}",
                "e4": f"{target:.6f}",
            }
            writer.writerow(values)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
