# How the PathMNIST CNN was improved

MedWeavePathCNN-v1 has about 95k parameters and is trained with U-shaped
split learning across 4 simulated hospitals on PathMNIST: 28×28 colon
histology patches in 9 tissue classes. The network stayed the same size
throughout. Two changes to the training recipe took mean test accuracy from
0.79 to 0.88, past the same network trained centrally.

## Results

| Model | Validation acc | Test acc | Test macro F1 | Test ROC AUC | Hospital gap |
| --- | --- | --- | --- | --- | --- |
| Step 1: baseline | 0.921 | 0.791 ± 0.011 | 0.736 ± 0.018 | 0.961 ± 0.002 | 13.5 pts |
| Step 2: + augmentation | 0.915 | 0.873 ± 0.005 | 0.831 ± 0.003 | 0.986 ± 0.001 | 3.4 pts |
| **Step 3: + GroupNorm, weight decay, cosine LR** | 0.911 | **0.883 ± 0.009** | **0.834 ± 0.011** | **0.987 ± 0.000** | **0.7 pts** |
| Reference: centralized baseline | 0.944 | 0.838 ± 0.011 | 0.786 ± 0.016 | 0.971 ± 0.008 | one model |

With test-time augmentation (averaging the 8 orientations), Step 2 reaches
0.883 test accuracy and Step 3 reaches 0.887.

Every number is a mean ± standard deviation over independent repeats (3 per
step, 2 for Step 3), each with its own seed. All metrics are macro-averaged
over the 9 classes, except accuracy. ROC AUC is one-vs-rest, the MedMNIST
benchmark metric.

- **Training:** the graphs show loss and accuracy measured during training.
  After a fresh `reproduce.py` run they also show training F1 and AUC, scored
  in eval mode on a fixed 10,000-image sample.
- **Validation:** the 10,004-image validation split. The round with the best
  validation accuracy is the one that gets reported.
- **Test:** the 7,180-image test split, scored once on that round.
- **Hospital gap:** best minus worst hospital on test accuracy, in percentage
  points.

![Training, validation and test metrics per step](figures/metrics_by_split.png)

![Per-round training and validation curves](figures/learning_curves.png)

![Test accuracy per hospital](figures/hospital_agreement.png)

![Test confusion matrices, baseline vs best](figures/confusion_test.png)

Test ROC curves (`roc_test_macro.png`, `roc_test_per_class.png`) are drawn
by a fresh `reproduce.py` run, which saves the test predictions they need.

## What changed and why

### Step 1: baseline

The baseline is v1 with BatchNorm, Adam at a constant 1e-3 and no
augmentation. Validation looked fine, but test accuracy was 0.79, and the
four hospitals disagreed by over 13 points on the same test set.

The cause is BatchNorm. Its running statistics live in the shared Backbone,
and every hospital's turn overwrites them, so at test time three of the four
hospitals normalise with statistics from someone else's data. Recomputing the
statistics per hospital raised test accuracy from 0.79 to 0.85 without
changing a single weight. That proved the statistics, not the learned
weights, were the problem.

### Step 2: data augmentation (the largest gain)

- **Random flips and 90° rotations.** A tissue patch has no "up", so every
  orientation is a valid training example. This gives eight times the
  variety for free.
- **Colour jitter on brightness, contrast and saturation.** PathMNIST's test
  split comes from a different clinical cohort (CRC-VAL-HE-7K) than training
  and validation (NCT-CRC-HE-100K), with different staining and scanning.
  Jitter teaches the model to ignore colour shifts of that kind.

This narrowed the gap between validation and test and gave the biggest jump
in test accuracy. Test-time augmentation (averaging the 8 orientations) is
reported separately as `test_*_with_tta`.

### Step 3: GroupNorm, weight decay and a cosine learning-rate schedule

- **GroupNorm instead of BatchNorm.** GroupNorm normalises each image by
  itself over groups of channels and keeps no running statistics, so there
  is nothing for hospitals to overwrite. This fixes the Step 1 problem
  directly: the hospitals now agree within about 1 point.
- **Weight decay 1e-4 (AdamW).** Mild regularisation for a model that
  already fits its training data well.
- **Cosine learning-rate decay after a 5% warm-up.** Large steps early, small
  steps late, so the last rounds settle instead of bouncing around.
  Validation curves become smooth and still rise at the final round.

### Reference: the same baseline trained centrally

This is the Step 1 network and recipe trained on all the data in one place.
It shows what the baseline could reach without split learning, so it is not
a target. Steps 2 and 3 beat it, because they fix recipe problems that hurt
both settings.

### Tried and dropped

Each of these was measured and dropped because it did not beat the current
best by more than one standard deviation on validation:

- shorter turns between handoffs
- slower or frozen Heads
- carrying the Backbone optimizer state between hospitals
- more dropout and label smoothing

A deeper v2 network was not explored further: the recipe changes were enough
to reach the target.

## Reproducing on another machine

You need Python 3.11+ and about 3 GB of free RAM per parallel training. The
first run downloads the dataset (205 MB from Zenodo, MD5-checked) to `data/`.

```bash
git clone <repo-url> MedWeave && cd MedWeave
git checkout <branch with this file>
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r experiments/requirements.txt

python -m experiments.pathmnist.reproduce              # exact rerun: 11 trainings
python -m experiments.pathmnist.reproduce --quick      # 1 repeat per step: 4 trainings, about a third of the time
mlflow ui --backend-store-uri sqlite:///mlflow.db      # open http://127.0.0.1:5000
```

- **Parallelism:** `--workers 2` runs fewer trainings at once on a laptop with
  8 GB of RAM, and `--workers 4` or more speeds things up on a bigger machine.
- **Figures:** the figures in this document are rewritten in `docs/figures/`.
  `python -m experiments.pathmnist.report` redraws them from `mlflow.db`
  without retraining.

In MLflow, open experiment **medweave-pathmnist**. It has four runs with the
names used above. Each run's description says what changed, and its
parameters list the exact recipe. The `command` parameter is the equivalent
single `run.py` call. The repeats sit nested underneath, and the figures are
under Artifacts → `figures/`.

The same seeds give the same data partitions, shuffles and initial weights on
every machine. Floating-point results still vary a little between CPUs and
thread counts, so expect numbers within about one standard deviation of the
table above, not identical digits.
