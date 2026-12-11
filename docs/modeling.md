# Modeling and Evaluation Notes

## Data contract

The official training file has one `label` column followed by `pixel0` through `pixel783`. Each image is a row-major, flattened 28 × 28 grayscale matrix with integer pixel values in the inclusive range 0–255. The official test file has the same ordered pixel columns without the target. Its sample submission defines sequential `ImageId` values from 1 and the required `Label` output field.

The loader checks those schemas before converting image arrays to `uint8` and labels to `int64`. CNN input is reshaped to `[batch, 1, 28, 28]`, converted to `float32`, and divided by 255. The logistic-regression baseline uses the same flattened normalized values.

## Candidates

### Multinomial logistic regression

The baseline uses scikit-learn's `SGDClassifier` with logistic loss, fixed regularization, a 100-epoch limit, and a fixed seed. This is a linear logistic classifier optimized with stochastic gradient descent; it avoids the excessive CPU cost of a full-batch LBFGS fit on every cross-validation fold.

### Convolutional neural network

The compact CNN applies two convolutional blocks (16 and 32 channels), max pooling, batch normalization, dropout, and a 128-unit dense layer before producing ten class logits. AdamW and cross-entropy loss are used. The trainer supports CPU execution and uses CUDA when available. During fold evaluation, training stops when validation loss has not improved for the configured patience; the weights with the best validation loss are restored.

## Validation protocol

Candidates use the same shuffled `StratifiedKFold` partitions, with three folds and seed 42 by default. Each fold's validation partition is used only for scoring. For CNN early stopping, a further stratified 10% split is made from that fold's training partition. This prevents the outer validation fold from influencing training duration or checkpoint selection. The CLI defaults to three maximum CNN epochs to keep a complete CPU comparison practical; increase `--epochs` for a longer search where compute is available.

Accuracy is recorded for every fold. The default selection rule chooses the highest mean accuracy and uses lower fold standard deviation to break ties. The final CNN epoch count is the median best epoch observed across folds; the selected model is then refit using every labeled training row. Logistic regression is likewise refit on every labeled row. Predictions preserve test-file order and are validated before writing.

## Baseline run

The initial official-data run used all 42,000 labeled rows, three folds, seed 42, and a maximum of three CNN epochs per fold. The CNN reached its best validation loss at epoch 3 in all folds. Results:

| Candidate | Fold accuracy | Mean accuracy | Standard deviation |
| --- | --- | ---: | ---: |
| Logistic-loss SGD baseline | 0.8806, 0.8888, 0.8825 | 0.8840 | 0.0035 |
| Compact CNN | 0.9827, 0.9840, 0.9839 | 0.9835 | 0.0006 |

The CNN was selected and refit for three epochs on the full training set. It generated 28,000 predictions with sequential IDs and all labels in the valid 0–9 range. The validated file is `output/submission.csv`; the machine-readable run details are in `reports/validation.json`.

## Kaggle submission

The generated `submission.csv` was uploaded through the Kaggle competition page. Kaggle marked the submission **Success** and returned a public score of **0.98717**. This leaderboard result evaluates Kaggle's test labels and is recorded separately from the training-only cross-validation estimate above.

## Reproducibility and interpretation

Python, NumPy, and PyTorch random seeds are set for CNN fits. Data loader shuffling uses a seeded generator. The validation report records the seed, fold scores, mean and standard deviation, selected candidate, and final CNN epoch count where applicable.

Cross-validation is an internal estimate, not an official leaderboard result. It can vary with library versions, hardware, and nondeterministic GPU kernels. The current default comparison is deliberately modest and is not a claim of state-of-the-art accuracy. Any leaderboard score should be recorded separately with the corresponding submission and Kaggle result.

## Known constraints

- The reference environment is CPU-only; runtime depends on the host CPU and configured thread count.
- The final submission is generated from a local run and must be uploaded to Kaggle by the user or through an explicitly requested browser session.
- Raw competition files and generated predictions are excluded from version control.
- This project does not fetch data or use Kaggle credentials from code.
