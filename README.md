# GAN from scratch

A generative adversarial network (GAN) built from scratch in PyTorch that learns to draw handwritten digits from the MNIST dataset. It has a fully connected baseline, a DCGAN-style convolutional version for comparison, and a conditional GAN that draws the digit you ask for.

![The same 64 noise vectors after epochs 1, 5, 10, 15 and 20](outputs/baseline/progress.png)

## Setup

Needs Python 3.12; a GPU is optional. Tested on a MacBook with an Apple M-series chip.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MNIST downloads into `data/` on the first run: about 12 MB, which unpacks to about 60 MB.

## Run everything

```bash
source .venv/bin/activate
bash run_all.sh
```

`run_all.sh` trains the classifier and the 3 GANs, then writes every image, plot and number into `outputs/`. It takes about 11 minutes on an Apple silicon MacBook. The scripts use an NVIDIA or Apple GPU when one is present, otherwise the CPU. Every script fixes its random seed, so a rerun on the same machine reproduces the same images and numbers.

## Run one piece

Run from the repo root with the environment active.

| What | Command | Writes |
| --- | --- | --- |
| Check the data | `python src/data.py` | `outputs/real_64.png` |
| Check the networks | `python src/models.py` | prints shapes and parameter counts |
| Train the baseline | `python src/train.py --model mlp --out outputs/baseline` | `samples/`, `losses.csv`, `config.json`, `generator.pt` |
| Train the convolutional GAN | `python src/train.py --model conv --out outputs/conv` | the same files in `outputs/conv/` |
| Samples at epochs 1, 5, 10, 15, 20 | `python src/plot_progress.py outputs/baseline` | `progress.png` |
| Loss curves | `python src/plot_losses.py outputs/baseline` | `losses.png` |
| Classifier used for evaluation | `python src/classifier.py` | `outputs/classifier.pt` |
| Quality and diversity | `python src/evaluate.py outputs/baseline` | `final_64.png`, `by_digit.png`, `class_distribution.png`, `closest_pairs.png`, `metrics.json` |
| Baseline against convolutional | `python src/compare.py outputs/baseline outputs/conv` | `outputs/comparison/` |
| Conditional GAN | `python src/cgan.py` | `outputs/cgan/`, including `ten_7s.png` |

## Layout

```text
src/        the code: data, models, training, plots, evaluation, comparison, conditional GAN
outputs/    every generated image, plot and number, one folder per run
report/     the report, REPORT.md and REPORT.pdf
run_all.sh  rebuilds outputs/ from scratch
```

Read the [report in Markdown](report/REPORT.md) or open the [PDF version](report/REPORT.pdf). The headline numbers are in `outputs/comparison/metrics.md` and `outputs/cgan/metrics.json`.

## Sources

| Code | Source |
| --- | --- |
| Data transform, `src/data.py` | The assignment sheet |
| Training loop, `src/train.py` | Algorithm 1 of Goodfellow et al. (2014), "Generative Adversarial Nets", with the non-saturating generator loss from the same paper |
| Optimizer settings; convolutional networks and `dcgan_init`, `src/models.py` | Radford et al. (2016), "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks" (DCGAN), and the PyTorch DCGAN tutorial, https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html |
| Classifier score, `src/evaluate.py` | The Inception Score of Salimans et al. (2016), "Improved Techniques for Training GANs", computed with this repo's own MNIST classifier |
| Conditional GAN, `src/cgan.py` | Mirza and Osindero (2014), "Conditional Generative Adversarial Nets" |
| Library calls | The PyTorch and torchvision documentation |
