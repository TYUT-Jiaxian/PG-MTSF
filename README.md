# PG-MTSF

This is the focused implementation of **PG-MTSF: A physics-guided
multi-time-scale forecasting paradigm for nonstationarity-aware regulating gate
prediction**.

## Developers

- Jiaxian Wang
- Ruochen Cao

## What is included

- Reversible IN-Flow with parameterized instance normalization and 8 affine
  coupling layers.
- Four temporal scales with patch lengths 8, 16, 24, and 48.
- Temporal attention, variable attention, target latent pooling, and exact
  multivariate inverse transformation.
- Calibrated Buckingham-Pi hydraulic prior, feasibility constraints, and true
  autograd monotonicity constraints.
- Alternating optimization of forecasting parameters and transformation
  parameters.
- Station configurations for SELH, BH, and DZH.
- A strict private-data boundary and tests based only on synthetic tensors.

## Public test data

[`PG-MTSF_synthetic_test.csv`](PG-MTSF_synthetic_test.csv) is a deterministic,
privacy-preserving dataset for checking the data loader, calibration script, and
end-to-end training workflow. It follows the same column schema and units as
the station input files, but it contains no observations from the study sites
and cannot reproduce the reported empirical results.

The file contains 1,200 records at 30-minute intervals, covering 25 days.
The generator uses 48 steps per day and 336 steps per week. With this interval,
96 input steps cover 48 hours and 8 forecast steps cover 4 hours.

The columns are `date` (synthetic timestamp), `zq` and `zh` (water levels in m),
`q` (total discharge in m³/s), and `e1` through `e4` (gate openings in mm).
The demonstration predicts `e4` and uses a chronological 70%/20%/10% split.

## Installation

Use Python 3.9 or later with PyTorch 2.2 or later.

```powershell
cd "<path-to-PG-MTSF>"
python -m pip install -e .
```

## Run the public example

From the repository root, run:

```sh
python scripts/train.py --config configs/synthetic.yaml --data PG-MTSF_synthetic_test.csv --device cpu --output outputs/synthetic_demo
```

This runs one training epoch, validation, and testing. The output folder contains
`best.pt` and `metrics.json`. The example retains the published BH configuration's
hydraulic parameters and uses an artificial maximum opening of 1,000 mm.
It tests software execution and does not validate the hydraulic prior or the
reported station performance.

To regenerate the public CSV, run `python scripts/generate_synthetic_test_data.py`.

## Train

```powershell
python scripts\train.py `
  --config configs\bh.yaml `
  --data "<local-data-file>.csv" `
  --output outputs\bh
```

The input CSV is read in place. Its path, rows, and summary statistics are not
stored in the checkpoint or metrics JSON.

## Test without private data

```powershell
python -m unittest discover -s tests -v
```
