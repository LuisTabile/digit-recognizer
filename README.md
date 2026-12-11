# Kaggle Digit Recognizer

A reproducible, CPU-friendly machine-learning workflow for Kaggle's [Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer). The project validates the official CSV contract, compares a multinomial logistic-regression baseline with a compact convolutional neural network (CNN), selects a candidate using stratified cross-validation, fits it on all labeled images, and writes a Kaggle-compatible submission.

## Competition task

Each row represents a 28 × 28 grayscale image flattened into 784 pixel columns. Pixel intensities range from 0 to 255. The training file includes a digit label from 0 to 9; the test file omits labels. Kaggle evaluates classification accuracy. A submission must contain `ImageId,Label` for all 28,000 test images in their original order, with IDs starting at 1.

The competition data is distributed under **CC BY-SA 3.0**, as listed on the [Kaggle Data page](https://www.kaggle.com/competitions/digit-recognizer/data). Obtain the files through Kaggle and review its terms before redistribution. The raw files and generated artifacts are intentionally excluded from Git.

## Project structure

```text
digit-recognizer/
├── data/                       # Local Kaggle CSV files; ignored by Git
├── docs/
│   └── modeling.md             # Evaluation and modeling decisions
├── output/                     # Generated submission; ignored by Git
├── reports/                    # Generated CV report; ignored by Git
├── src/digit_recognizer/
│   ├── cli.py                  # End-to-end command-line workflow
│   ├── evaluation.py           # Cross-validation and final model selection
│   ├── image_data.py           # CSV loading and image preparation
│   ├── models.py               # Logistic baseline and CNN architecture
│   ├── trainer.py              # Reproducible CPU/CUDA training
│   └── validation.py           # Input and submission contracts
├── tests/                      # Synthetic unit and integration tests
├── PLAN.md                     # Project plan and delivery checklist
└── pyproject.toml
```

## Requirements

- Python 3.10 or newer
- CPU is sufficient; CUDA is selected automatically when PyTorch detects a compatible GPU
- The competition files `train.csv`, `test.csv`, and `sample_submission.csv`

Install the package and development tools from the repository root:

```bash
python -m venv .venv
# Activate the environment using the command for your operating system.
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Place the three Kaggle files in `data/`. By default, the program expects:

```text
data/train.csv
data/test.csv
data/sample_submission.csv
```

## Run the workflow

```bash
python -m digit_recognizer
```

The default run compares both candidates with three shuffled stratified folds (seed 42), fits the selected candidate on all labeled rows, and writes. The linear logistic baseline is trained with stochastic gradient descent to keep CPU runtime practical.

- `output/submission.csv` — validated `ImageId,Label` predictions for Kaggle
- `reports/validation.json` — per-fold accuracy, mean accuracy, standard deviation, selected model, and run settings

Example with explicit paths and a shorter CNN search:

```bash
python -m digit_recognizer \
  --train data/train.csv \
  --test data/test.csv \
  --sample-submission data/sample_submission.csv \
  --output output/submission.csv \
  --report reports/validation.json \
  --folds 3 --epochs 3 --patience 3 --batch-size 128 --random-state 42
```

The installed console entry point is also available as `digit-recognizer` when the environment's scripts directory is on `PATH`. Run `python -m digit_recognizer --help` to see all options.

## Validation and reproducibility

The workflow checks exact pixel column names and order, nonempty input, missing values, integer pixel and label types, the 0–255 pixel range, all ten training classes, sample-submission row count and sequential IDs, and final submission columns, length, IDs, and label range. All splits and model initialization use a fixed random seed. The CNN's early-stopping data is drawn only from each cross-validation training fold.

The cross-validation mean and fold standard deviation estimate performance on held-out training rows; they are not the Kaggle public leaderboard score. The competition test labels are unavailable, and no leaderboard feedback is used for model selection. Method details and limitations are in [`docs/modeling.md`](docs/modeling.md).

## Initial validation results

On the official 42,000-row training file, the three-fold mean accuracy was **0.9835** for the selected compact CNN and **0.8840** for the logistic-loss SGD baseline. The generated submission has 28,000 rows and passes the competition schema checks. These are internal cross-validation results; no leaderboard score is claimed. See [`docs/modeling.md`](docs/modeling.md) for fold scores and run settings.

## Tests and style checks

The tests use synthetic data and do not require Kaggle credentials or the full competition files:

```bash
python -m pytest
python -m ruff check .
```

## License and attribution

The competition dataset's stated license is **CC BY-SA 3.0**. This repository's source code is provided under the MIT License; see [`LICENSE`](LICENSE). Dataset terms remain applicable to the competition data and are separate from the source-code license.
