# Project Plan and Delivery Status

## Objective

Build a reproducible multiclass image-classification workflow for Kaggle's [Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer). Train on the labeled handwritten-digit images, predict one digit for each test image, and generate a Kaggle-compatible submission.

## Competition contract

- The target is the digit label from 0 through 9.
- Each image is represented by 784 grayscale pixel values for a 28 by 28 image.
- Pixel values are integers in the inclusive range 0 to 255.
- The training file contains the `label` target and the pixel columns; the test file contains only pixel columns.
- Generate exactly `ImageId,Label`, with one prediction per test row and `ImageId` numbered from 1 in test-file order.
- Optimize and report categorization accuracy using training-only held-out cross-validation.
- Do not commit competition data, generated predictions, reports, credentials, or other private configuration.

## Implementation plan

1. **Create an isolated repository.** Keep this Kaggle task under its own `digit-recognizer/` directory and initialize a dedicated Git repository.
2. **Acquire and inspect the official files.** Download the competition archive through the competition page. Confirm row counts, pixel column names and order, target classes, missing values, and the sample submission schema before finalizing the input contract.
3. **Build a layered Python package.** Separate data loading and validation, image preparation, candidate model construction and evaluation, submission validation, and the command-line workflow into focused modules.
4. **Establish baselines and compare image classifiers.** Start with a logistic-loss linear classifier trained with stochastic gradient descent on normalized pixels. Compare it with a compact convolutional neural network (CNN) that can train on CPU and optionally use CUDA when available. Avoid full-data RBF SVC as a default because its training cost grows poorly for 42,000 images.
5. **Use leakage-safe evaluation.** Compare candidates with the same three shuffled stratified folds and a fixed seed to keep CPU runtimes manageable. Within each fold, use only that fold's training data for optimization and early stopping. Report mean accuracy and fold variability, and choose candidates without using Kaggle test labels or repeatedly tuning to leaderboard feedback.
6. **Train and validate the final candidate.** Refit the selected model on all labeled rows, preserve the test-file order, generate `ImageId,Label`, and validate row count, IDs, column order, and integer labels from 0 through 9.
7. **Document and verify the deliverable.** Write the README, model/evaluation notes, setup instructions, and experiment history in English. Add synthetic tests for data contracts, image transformations, model behavior, and submission output; run the tests and style checks before delivery.

## Planned architecture

- `validation.py`: training/test schema checks and submission-format validation.
- `image_data.py`: validated loading, pixel normalization, and tensor dataset preparation.
- `models.py`: the multinomial logistic baseline and a configurable `DigitCNN` PyTorch model.
- `trainer.py`: CPU/CUDA-aware CNN training, fold-local early stopping, and fixed-epoch final fitting.
- `evaluation.py`: shared stratified folds, candidate comparison, and final fit policy.
- `cli.py`: input/output paths, model evaluation, report generation, and submission CSV creation.
- `tests/`: synthetic unit and integration tests that do not require Kaggle credentials.
- `docs/`: detailed modeling, validation, and reproduction notes.

## Evaluation and selection criteria

- Primary metric: classification accuracy, matching the competition metric.
- Default validation design: three-fold shuffled stratified cross-validation with a fixed random seed, after confirming every digit class supports three folds. The CNN uses a fold-local early-stopping split inside each training partition.
- Report fold scores, their mean, and standard deviation for every retained candidate.
- Keep final model selection separate from the competition test set. The test file has no labels.
- Kaggle leaderboard results are recorded as external observations and are not substitutes for training-only validation.

## Data and generated files

Competition files will be stored in `data/`. Generated CSV submissions will be stored in `output/`, and validation reports in `reports/`. These paths must be ignored by Git. The competition page identifies the dataset license as **CC BY-SA 3.0**; consult the competition's [Data page](https://www.kaggle.com/competitions/digit-recognizer/data) before redistributing the raw files.

## Data inspection

The downloaded files contain 42,000 training images with 785 columns (`label` plus `pixel0` through `pixel783`), 28,000 test images with 784 pixel columns, and a 28,000-row `sample_submission.csv` with `ImageId,Label`. The pixel columns are in the expected row-major order, values range from 0 to 255, all ten digit classes are represented, and the inspected files contain no missing values. The local environment provides PyTorch 2.12.1 on CPU; the implementation must remain CPU-compatible and select CUDA only when available.

## Status

- [x] Inspect the competition overview, metric, submission schema, image dimensions, and data license.
- [x] Create the task-specific directory and initialize its Git repository.
- [x] Download and inspect the official data files.
- [x] Implement data contracts, image preparation, candidate evaluation, and submission generation.
- [x] Add and run synthetic tests and code-quality checks (19 tests pass; Ruff checks pass).
- [x] Run the official-data workflow and record measured validation results (CNN mean accuracy 0.9835; linear baseline 0.8840; 28,000-row submission validated).
- [x] Submit a validated candidate through Kaggle and record its public score (submission succeeded; public score 0.98717).
