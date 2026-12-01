#!/usr/bin/env bash
# Generate the dataset, run all eight experiments and write results/summary.md.
set -euo pipefail
python -m fruitgrade.generate --out data/synthetic --n 3450 --seed 42 --montage docs/sample_grid.png
python -m fruitgrade.train --data data/synthetic --out results --seed 42
