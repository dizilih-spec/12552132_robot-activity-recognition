# Deep Learning vs. Classical ML for Robot Activity Recognition on REASSEMBLE

**Applied Deep Learning, Assignment 2 (Hacking)**
Hasan Hüseyin Dizili · Matr.-Nr. 12552132 · TU Wien, WS 2026 · Project type: *Beat the classics*

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A robot arm picks, inserts, removes and places gears of three sizes. Given the proprioceptive
sensor stream of one trimmed action clip, the task is to predict which of **13 actions**
(4 actions × 3 gear sizes + `no_action`) it shows. This repository compares a classical
pipeline (hand-crafted statistics + Random Forest) with end-to-end deep sequence models
(1D-CNN, TCN, bidirectional GRU and variants)
**on exactly the same session-level splits and with the same metric**.

---

## 1. Summary for Assignment 2

| | |
|---|---|
| **Error metric** | Macro-averaged F1 score over the action classes of the test split (accuracy reported alongside) |
| **Target** | Beat the classical Random Forest re-trained on the **same** splits, i.e. test macro-F1 **≥ 80 %** (the RF reaches 79.9 %; my earlier ML project reported ≈ 80 % accuracy) |
| **Achieved** | **81.1 % ± 3.9** test macro-F1 (81.4 % accuracy) with an ensemble of 5 bidirectional GRUs on gripper + force/torque channels (`configs/11_gru_gripper_wrench_ensemble.yaml`). Target reached, but only narrowly: the ensemble wins on 3 of 5 splits, and the gap (+1.2 points) is smaller than the split-to-split spread |

### Why macro-F1?
The classes are mildly imbalanced (`no_action` has 94 segments, the other classes 49–68).
Accuracy would favour the frequent classes; macro-F1 weighs every action equally.
Accuracy is still reported, because the course's starter metrics and my earlier work use it.

### Results
Mean ± standard deviation over **5 random session splits** (70 / 15 / 15 % of the 89 recording
sessions; each test split holds ≈ 100 segments, so a single split would be too noisy to rank
models). "Splits won" counts the splits on which a model's test macro-F1 is higher than the
Random Forest's on the very same split.

| Experiment | Test macro-F1 | Test accuracy | Val macro-F1 | Splits won vs. RF | Parameters |
|---|---:|---:|---:|---:|---:|
| 00_random_forest | **79.9** ± 6.6 | 80.0 ± 6.0 | 83.7 | – | – |
| 01_cnn_baseline | **58.6** ± 4.2 | 60.0 ± 4.5 | 67.9 | 0/5 | 54541 |
| 02_cnn_augmented | **59.2** ± 4.9 | 61.0 ± 5.3 | 67.3 | 0/5 | 54541 |
| 03_tcn_augmented | **63.1** ± 6.2 | 65.7 ± 3.8 | 68.0 | 0/5 | 98189 |
| 04_gru_augmented | **63.6** ± 6.5 | 66.3 ± 5.4 | 73.0 | 0/5 | 117773 |
| 05_two_branch_augmented | **60.4** ± 2.8 | 61.5 ± 3.3 | 67.4 | 0/5 | 100301 |
| 06_statistics_fusion_tcn | **59.5** ± 3.5 | 61.7 ± 4.0 | 69.1 | 0/5 | 114650 |
| 07_tcn_gripper | **74.6** ± 3.4 | 75.3 ± 4.6 | 84.7 | 1/5 | 89229 |
| 08_tcn_gripper_wrench | **77.1** ± 5.3 | 77.0 ± 5.0 | 84.5 | 1/5 | 90765 |
| 09_gru_gripper_wrench | **79.7** ± 4.5 | 80.0 ± 5.0 | 86.2 | 2/5 | 106637 |
| 10_tcn_gripper_wrench_ensemble | **77.5** ± 2.5 | 78.4 ± 2.1 | 82.9 | 1/5 | 453825 |
| 11_gru_gripper_wrench_ensemble | **81.1** ± 3.9 | 81.4 ± 4.4 | 85.8 | 3/5 | 533185 |

![learning curves](docs/figures/learning_curves.png)

### Time spent (work-breakdown structure from Assignment 1)

| # | Task | Planned (h) | Actual (h) |
|---|---|---:|---:|
| 1 | Dataset preparation (cache, normalisation, fixed-length sequences, `Dataset`) | 10 | 0.5 |
| 2 | Designing and building the networks (CNN, TCN, GRU, two-branch; shared training code) | 18 | 0.25 |
| 3 | Training and fine-tuning (augmentation, class weights, hyperparameters, seeds) | 20 | 1.25 |
| 4 | Evaluation and comparison (RF baseline on same split, confusion matrices, error analysis) | 8 | 0.25 |
| – | Software engineering (tests, CI, packaging, documentation) – *not planned* | 0 | 0.25 |
| | **Total for Assignment 2** | **56** | **2.5** |

The actual times are far below the plan for two reasons: the classical pipeline, the dataset
loader and the feature ideas already existed from my Machine Learning (384.185) project, and
most of the "training" hours were unattended compute (≈ 1.5 h CPU for the final 5-split sweep).
The plan had assumed slow GPU iterations in Colab, but all models turned out to train on a CPU.

Tasks 5–7 of the original plan (demo application, report, presentation) belong to Assignment 3.

---

## 2. Quick start

Python ≥ 3.11. Every single model trains in 10–90 s **on a CPU**; no GPU is required.

```bash
git clone https://github.com/<user>/12552132_robot-activity-recognition.git
cd 12552132_robot-activity-recognition
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,plots]"        # or: pip install -r requirements.txt && pip install -e .
pytest                               # 31 tests, ~10 s
```

### Data
The raw dataset (`train.zip`, ~6 GB, mostly JPEG frames) is provided by the course. It is
**not** stored in this repository. Convert it once into a ~MB-sized proprioception cache:

```bash
robot-activity-recognition build-cache --source /path/to/train.zip --output data/proprioception_cache.npz
```

The zip is read in place, so the frames are never extracted. `cache_builder.py` has no
package dependencies, so it can also be uploaded to Colab on its own
(see [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb)).
The ready-made cache (`proprioception_cache.npz`) and the weights of the best model are attached
to the GitHub release `v0.2.0`.

### Reproduce all results
```bash
robot-activity-recognition baseline --cache data/proprioception_cache.npz --output runs --split-seeds 0 1 2 3 4
robot-activity-recognition sweep    --cache data/proprioception_cache.npz --output runs --split-seeds 0 1 2 3 4
python scripts/make_report.py --runs runs --figures docs/figures \
    --curves 01_cnn_baseline 03_tcn_augmented 07_tcn_gripper 09_gru_gripper_wrench \
    --confusion 00_random_forest 11_gru_gripper_wrench_ensemble
```
The full sweep (11 configs × 5 splits, ensembles included) takes about 1.5 h on a laptop CPU.
A single experiment: `robot-activity-recognition train --cache ... --config configs/09_gru_gripper_wrench.yaml`.

---

## 3. Architecture

```mermaid
flowchart LR
    A[train.zip<br/>frames + proprioception] -->|cache_builder<br/>last reading per frame| B[(proprioception_cache.npz<br/>37 channels per frame)]
    B --> C[split by recording<br/>train / val / test]
    C --> D[quaternion sign fix → random crop* → resample to 64 frames<br/>→ z-score → scaling* + jitter* → + log-duration channel]
    D --> S[channel selection<br/>e.g. gripper + force/torque]
    S --> E1[1D-CNN]
    S --> E2[TCN]
    S --> E3[BiGRU]
    S --> E4[two-branch / statistics-fusion]
    E3 --> EN[soft-voting ensemble of 5]
    C --> F[statistical features → Random Forest]
    E1 & E2 & EN & E4 & F --> G[macro-F1 / accuracy / confusion matrix]
```
`*` training only.

| Module | Responsibility |
|---|---|
| `data/cache_builder.py` | raw folder or zip → compact `.npz` (stand-alone, Colab-friendly) |
| `data/segments.py` | load cache, leakage-free split by recording |
| `data/preprocessing.py` | quaternion sign consistency, resampling, standardisation |
| `data/augmentation.py` | temporal crop, channel scaling, Gaussian jitter |
| `data/dataset.py` | PyTorch `Dataset` assembling the full input pipeline |
| `models.py` | CNN, TCN, BiGRU, two-branch and statistics-fusion classifiers |
| `training.py` | AdamW + cosine schedule, class weights, early stopping on val macro-F1, ensembles |
| `classical_baseline.py` | Random Forest on hand-crafted statistics (the "classic") |
| `evaluation.py` | post-processing (logits → classes) and metrics |
| `cli.py` | `build-cache`, `baseline`, `train`, `sweep` commands |

### Design decisions worth knowing
* **Split by session, not by segment.** Segments of one session share gear positions and sensor
  offsets; a random segment split would leak near-duplicates into the test set and inflate scores.
  Camera duplicates (`_cam1`/`_cam2`) of one session always stay together.
* **Five random session splits** instead of one: with ≈ 100 test segments per split, the score of
  one model varies by ± 4–7 points between splits – more than most differences between models.
* **Early stopping on the validation split, reporting on the test split.** The test split is
  never used for any decision.
* **Quaternion sign.** `q` and `−q` are the same rotation, and the gripper points down so the
  sensor's sign can flip between frames (`qw ≈ 0`). Signs are aligned to a reference
  quaternion so the network does not see artificial jumps.
* **Fixed length + duration channel.** Resampling to 64 frames lets clips be batched and
  compared by shape; the original length (log-scaled) is appended so speed is not lost.
* **Class weights ∝ 1/√frequency** instead of 1/frequency, which over-corrects tiny classes.
* **Same features for the Random Forest** as my earlier ML project (mean, std, min, max, first,
  last per channel + duration), re-trained on the identical splits for a fair comparison.
* **Differences to the Assignment 1 plan.** All 37 proprioceptive channels are available (the plan
  said 17); channel selection then turned out to matter most. The course data has no official
  validation/test folders, so splits are drawn over sessions instead of using an official split.

---

## 4. Experiments and insights
Experiments in the order I ran them; every change was motivated by the previous result.

**1. Baselines on all 37 channels (01–05): far below the classic.** A plain 1D-CNN reaches
58.6 % macro-F1, the Random Forest 79.9 %. The learning curves show the reason: train F1 goes
to ~100 % while validation F1 plateaus at ~65–70 %, i.e. strong **overfitting** (≈ 500 training
clips, 37 channels). Augmentation (crop, jitter, scaling) helped only marginally (+0.6), stronger
architectures somewhat more (TCN 63.1, BiGRU 63.6). The two-branch model with a dedicated gripper
branch (planned in Assignment 1) did not help (60.4).

**2. Error analysis: what does the Random Forest use?** Its feature importances are dominated
by the **gripper opening** (mean, min, first and last value of `gripper_positions`), followed by
force/torque statistics. Hypothesis: the networks *can* see these levels, but are drowned out by
irrelevant channels. Two tests:
* Giving the network the RF's summary statistics through an extra branch (06,
  `statistics_fusion`) did **not** help (59.5) – the information was not the problem.
* A diagnostic with scikit-learn on the RF's own features (splits 0–2): logistic regression and
  an MLP reach only 48 % / 46 % on all features, but the MLP reaches **68 %** with the gripper features alone.
  The RF selects features implicitly; dense models do not, and with this little data they fit
  session-specific details of the pose and joint channels.

**3. Input channel selection (07–09): the decisive step (+16 points).** Feeding only the gripper
opening raises the TCN from 63.1 to 74.6; adding the 6 force/torque channels gives 77.1 (TCN)
and **79.7** (BiGRU), on par with the Random Forest. Less input was the best regulariser.

**4. Ensembles (10–11).** Averaging the probabilities of 5 networks trained with different seeds
reduces variance: the TCN ensemble mainly becomes more stable (± 2.5 instead of ± 5.3), the
**BiGRU ensemble reaches 81.1 %** and is the best model, ahead of the Random Forest on 3/5 splits.

**What remains hard.** Both models confuse the same classes (see confusion matrices summed over
all test splits): *pick medium / pick large* and *remove medium / remove large*. This is
physically plausible – during a pick the gripper is open for most of the clip and only closes at
the end, so the gear size is visible in a few frames only. Clear actions such as *place* or
*insert* are recognised almost perfectly by both. A next step would be adding the camera frames,
which show the gear size from the start.

**Data quality findings while building the pipeline.**
* 291 frames have no proprioception reading at all (empty arrays); the starter code crashes on
  them. They are filled with the previous reading (`cache_builder.fill_missing_frames`).
* 9 of the 98 recordings are the **same session listed twice** (`_cam1` / `_cam2`). Treating them
  as separate recordings would duplicate segments and could leak a session into both train and
  test. They are grouped into one session and only one camera view is kept (89 sessions, 690 segments).
* The orientation quaternion is near `qw ≈ 0`, so its sign flips between frames; see design decisions.

| Random Forest | Best deep model (11) |
|---|---|
| ![](docs/figures/confusion_matrix_00_random_forest.png) | ![](docs/figures/confusion_matrix_11_gru_gripper_wrench_ensemble.png) |



---

## 5. Software quality
* Tests (`pytest`, 31 tests): cache building from folder *and* zip, label parsing, empty-frame
  filling, camera-duplicate handling, quaternion handling, resampling, standardisation, channel
  selection, every augmentation, post-processing, metrics, class weights, split leakage, all model
  output shapes, and an **end-to-end training smoke test** (fake dataset → cache → 3 CPU epochs
  → saved model, plus a 2-member ensemble) that also runs in CI.
* CI: GitHub Actions runs `ruff check`, `ruff format --check` and `pytest` on every push.
* Formatting/linting: `ruff` (line length 100). Dependencies: `pyproject.toml` / `requirements.txt`.
* Binary files (dataset, cache, weights) are excluded via `.gitignore` and shipped as release assets.

## 6. References
1. D. Sliwowski et al., "Demonstrating REASSEMBLE: A Multimodal Dataset for Contact-rich Robotic Assembly and Disassembly," *RSS*, 2025. arXiv:2502.05086
2. S. Bai, J. Z. Kolter, V. Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling," arXiv:1803.01271, 2018.
3. H. Ismail Fawaz et al., "Deep learning for time series classification: a review," *Data Mining and Knowledge Discovery* 33(4), 2019.
