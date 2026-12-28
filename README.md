# PG-MTSF

This is the focused implementation of **PG-MTSF: A physics-guided
multi-time-scale forecasting paradigm for nonstationarity-aware regulating gate
prediction**. It has been reconstructed against the original manuscript and
deliberately contains no private observations.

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

The implementation follows the original manuscript relation
`delta_h/e = i (K_b/e)^j`. Hydraulic calibration uses the selected prediction
target as the representative gate opening; it does not average future openings
from other gates. The multivariate inverse transformation is completed with
auxiliary latent channels so that the target prediction can be reconstructed
without using future observations.

## Installation

Use Python 3.9 or later with PyTorch 2.2 or later.

```powershell
cd "<path-to-PG-MTSF>"
python -m pip install -e .
```

## Required configuration

Copy the station configuration to an ignored local file and fill the design
maximum opening. Do not add a private CSV path to the committed station file.

```powershell
Copy-Item configs\bh.yaml configs\local-bh.yaml
```

The committed station configurations include the calibration coefficients
reported in Appendix B of the manuscript. Only the confidential data path and
the engineering design maximum remain local. Edit this field in the local file:

```yaml
physics:
  maximum_gate_opening: 0  # replace 0 with the engineering design maximum
```

The opening columns are assumed to be in millimetres. If they are already in
metres, change `gate_scale_to_m` from `0.001` to `1.0`.

## Recalibrate the hydraulic prior

Calibration uses only the chronological training 70% and writes only aggregate
coefficients, never rows from the CSV.

```powershell
python scripts\calibrate_physics.py `
  --config configs\local-bh.yaml `
  --data "<private-data-directory>\BH.csv" `
  --output outputs\bh-calibration.json
```

The script fits `log10(delta_h/e)` as the response and `log10(K_b/e)` as the
predictor, exactly following Section 3.2.2. It uses the representative target
gate and the chronological training 70% only. The output can be compared with
the Appendix B values without writing or uploading any source observations.

## Train

```powershell
python scripts\train.py `
  --config configs\local-bh.yaml `
  --data "<private-data-directory>\BH.csv" `
  --output outputs\bh
```

The input CSV is read in place. Its path, rows, and summary statistics are not
stored in the checkpoint or metrics JSON.

## Test without private data

```powershell
python -m unittest discover -s tests -v
```

## Privacy checklist before public release

1. Keep all observations outside this directory.
2. Run the tests and `python scripts/privacy_check.py`.
3. Run `git status --ignored` and verify that no data, local YAML, checkpoint,
   plot, or log is staged.
4. Publish only this focused directory, not the original experimental tree.
5. Public source code is maintained at
   `https://github.com/TYUT-Jiaxian/PG-MTSF`. Archive a reviewed release with a
   DOI when the manuscript version is finalized.
