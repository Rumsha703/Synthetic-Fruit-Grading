# Synthetic Fruit Grading: Domain-Shift Robust CNN

A small research project on training a convolutional neural network (CNN) to grade fruit from **synthetic conveyor images with automatically generated labels**, and on measuring how well it holds up when the lighting changes.

The main question: *a model trained on synthetic images can score very highly under its training conditions. Does that score survive unseen lighting, and what helps?*

![Sample images: one row per lighting set-up, two examples each of grade A, B and C](docs/sample_grid.png)

*Columns, left to right: grade A, A, B, B, C, C. Rows 4 to 6 are the unseen test lighting.*

## What the project does

1. **Generates 3,450 synthetic conveyor images** with OpenCV and NumPy (`fruitgrade/generate.py`). Each image is rendered from known parameters (grade, defect layout, lighting, blur), so the grade label comes straight from the generator and **no manual annotation is needed**.
2. **Trains a PyTorch CNN in eight configurations** (`fruitgrade/configs.py`), varying network size, dropout, data augmentation and OpenCV pre-processing.
3. **Evaluates each model** on in-condition test images and on **unseen lighting**, with per-grade recall and a per-lighting breakdown, so weak spots such as subtle blemishes in poor light are visible.

## Dataset design

| Split | Images | Lighting set-ups | Purpose |
|---|---|---|---|
| train | 1,608 | neutral, bright, soft gradient | model training |
| val | 344 | same as train | model selection |
| test_in | 348 | same as train | in-condition accuracy |
| test_unseen | 1,150 | **dim, warm low light, side glare** | robustness to unseen lighting |

- **Grades:** A (no defects), B (subtle blemishes: one or two small, low-contrast spots) and C (heavy defects: several large, dark spots, sometimes a scar). Classes are balanced.
- **Scenarios:** every image also varies blur (none, Gaussian, motion), fruit colour, position and size, belt texture and sensor noise. Fruit colour is independent of grade, so it cannot be used as a shortcut.
- **Reproducible:** each image is seeded from `(seed, index)`, so the same command always produces the same dataset.

## Experiments

| Config | Network widths | Dropout | Augmentation | OpenCV pre-processing |
|---|---|---|---|---|
| c1_small_baseline | 16-32-64 | 0 | no | no |
| c2_small_dropout | 16-32-64 | 0.3 | no | no |
| c3_wide_baseline | 32-64-128 | 0 | no | no |
| c4_deep_baseline | 16-32-64-128 | 0 | no | no |
| c5_small_augment | 16-32-64 | 0 | yes | no |
| c6_small_preprocess | 16-32-64 | 0 | no | yes |
| c7_small_aug_preprocess | 16-32-64 | 0 | yes | yes |
| c8_wide_aug_preprocess | 32-64-128 | 0.3 | yes | yes |

- **Augmentation** (`transforms.augment_image`): flips, brightness gain 0.7-1.4, per-channel colour gain, directional lighting gradient, blur and noise. The ranges are deliberately narrower than the unseen test lighting, so the unseen set remains a real test.
- **OpenCV pre-processing** (`transforms.preprocess_image`): gray-world white balance followed by CLAHE on the lightness channel.
- All models use the same training recipe: Adam, learning rate 1e-3, 20 epochs, batch size 64. The best epoch is chosen on the validation split.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                      # data generator, transforms and metrics tests
bash scripts/run_all.sh     # generate data, train 8 configs, write results/summary.md
```

Or step by step:

```bash
python -m fruitgrade.generate --out data/synthetic --n 3450 --seed 42 --montage docs/sample_grid.png
python -m fruitgrade.train --data data/synthetic --out results
python -m fruitgrade.train --configs c1_small_baseline c7_small_aug_preprocess --epochs 5   # quick run
python -m fruitgrade.summarise --results results
```

Training runs on a CPU in a reasonable time because the images are only 96 x 96 pixels. A GPU is used automatically if available.

## Results

Running the pipeline writes `results/summary.md` (one row per configuration), `results/accuracy_by_config.png` and one JSON file per configuration with confusion matrices and a per-lighting breakdown. The summary reports:

- in-condition test accuracy and unseen-lighting test accuracy,
- the drop between them,
- recall for grade B (subtle blemishes) on unseen lighting overall and on dim lighting specifically.

Results depend on the seed and on your hardware. Paste your own table from `results/summary.md` here after running:

| Config | In-condition acc. | Unseen-lighting acc. | Grade B recall (dim) |
|---|---|---|---|
| _TODO: paste from results/summary.md_ | | | |

## Repository structure

```
fruitgrade/
  generate.py    synthetic image generator, automatic labels, dataset split
  transforms.py  augmentation and OpenCV pre-processing
  dataset.py     PyTorch dataset
  models.py      configurable CNN
  configs.py     the eight experiment configurations
  train.py       training and evaluation
  metrics.py     accuracy, confusion matrix, per-class recall
  summarise.py   results table and plot
tests/           unit tests for generation, transforms and metrics
scripts/         run_all.sh
docs/            sample image grid
```

## Limitations

- **Synthetic only.** Every image comes from a simple hand-written 2D renderer. Nothing here has been validated on real fruit, so the numbers are not real-world grading accuracy.
- **One renderer for train and test.** The unseen test changes the lighting but not the rendering method, so it measures lighting robustness only, not the full synthetic-to-real gap.
- **Simplified task.** Three grades defined by defect size and severity, not a retailer specification.

## Next steps

1. **Validate on real fruit**, with manual quality grading as ground truth.
2. Replace the 2D renderer with a physically based pipeline (physics-based fruit placement, photorealistic rendering, camera and lens settings matched to the real vision system).
3. Track recall per defect type and per lighting condition, not just overall accuracy, since missed subtle defects are the costly errors in grading.

## Licence

MIT. See `LICENSE`.
