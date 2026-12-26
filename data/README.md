# Private data boundary

Do not place station observations in the repository. Pass the CSV path to the
training or calibration script with `--data`. The loader reads the file locally
and does not copy it into this project.

Expected columns are declared in each station configuration. The current local
datasets use:

- SELH: `date,zq,zh,q,e1,e2`, with `e2` as the prediction target.
- BH and DZH: `date,zq,zh,q,e1,e2,e3,e4`, with `e4` as the target.

The committed `.gitignore` rejects common tabular, array, checkpoint, and local
configuration formats. Review `git status` before publishing any revision.
