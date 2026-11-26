#!/usr/bin/env bash
# Rebuild every result from scratch: trains 3 GANs and the classifier, then writes all images, plots and numbers.
# Run from the repo root with the virtual environment active: bash run_all.sh
set -e  # stop at the first error

python src/data.py
python src/classifier.py

python src/train.py --model mlp --out outputs/baseline
python src/plot_progress.py outputs/baseline
python src/plot_losses.py outputs/baseline
python src/evaluate.py outputs/baseline

python src/train.py --model conv --out outputs/conv
python src/plot_progress.py outputs/conv
python src/plot_losses.py outputs/conv
python src/evaluate.py outputs/conv
python src/compare.py outputs/baseline outputs/conv

python src/cgan.py
python src/plot_progress.py outputs/cgan
