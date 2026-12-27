---
venue: ICRA
year: 2026
repo: CEA-LIST__FIDeL
url: https://github.com/CEA-LIST/FIDeL
commit: 33f67be
paper: Failure Identification in Imitation Learning via Statistical and Semantic Filtering
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (run_demo.sh, fast_eval.py, score_table.py, ot_check.py, get_botfails.py, CRITERION.txt, requirements.lock.txt, shims/, patches/)
base_image: python:3.10-slim-bookworm
gpu_required: "optional (ResNet18 runs on the CPU; DINOv2 was run on the GPU only)"
data: "downloaded: Real-pi soldering_2 (0.9 GB, Google Drive) and BotFails, 10 tasks, configured camera only (about 5 GB, Hugging Face kantine/BotFails)"
demo: "builds the memory of frozen ResNet18 and DINOv2 features from the expert episodes, scores the test episodes and prints AUROC and best F1 next to Table I"
run_command: "docker build -t fidel . && docker run --rm --gpus all -e BOTFAILS=1 -v $PWD/work:/work fidel"
result: partial
result_detail: "BotFails, mean of the 10 tasks, matches Table I: AUROC 70.04 / F1 60.97 (ResNet18) and 68.73 / 61.92 (DINOv2), paper 70.50 / 62.90. Real-pi soldering is outside the fixed 3-point band, on the better side: 92.40 / 85.83 and 90.31 / 80.36, paper 86.72 / 78.29, so the criterion is FAIL. Extra check after the verdict: the distance written in the paper (optimal transport, scaled by the standard deviation, DINOv2, every 8th frame, own implementation) gives 86.19 / 77.12. Fig. 5 thresholds not matched, Fig. 6 (semantic filter) not run"
fixes: "placeholders for two threshold modules that eval.py imports and the repository lacks; ResNet18 preprocessing of the expert frames (ToTensor on a tensor); memory display without a GPU; package versions pinned and av added; batched version of the same score for the 11 tasks"
image_size: 6.87 GB
build_minutes: 20
work_minutes: 290
date: "2026-12-27"
---

## Summary

FIDeL scores each video frame of a robot by its distance to a memory of nominal demonstrations, built with a frozen encoder; no network is trained. All data of Table I are public: the Real-pi soldering task (Google Drive, `download_data.sh`) and the 10 BotFails tasks (Hugging Face, linked from the project page). I scored all 11 tasks with both encoders of the paper.

- **BotFails row of Table I: reproduced**, within 2 points for both encoders.
- **Real-pi row: not within the 3-point band.** The released default distance does better than the paper. The distance described in the paper's text, run afterwards as an extra, comes within 1.2 points.
- The authors' own `main.py`, with two small repairs, runs end to end and gives the same numbers as my batched scorer.
- The thresholds of Fig. 5 were not matched and the semantic filter was not run.

The criterion, fixed before the first scoring run, needed both rows with the same encoder: **FAIL**, hence `partial`.

## Repository

`src/main.py` runs `store_memory_data.py` (expert features, mean and standard deviation per frame index and patch), `eval.py` (score and threshold per test frame) and `plot/compute_threshold_score.py` (metrics against `Labels/`). The default is ResNet18, `distance_type: euclidean`, a global conformal threshold and no vision-language model. There is one branch, and there were no issues or pull requests on 2026-12-27.

## Steps

1. **Paper.** Table I (read as text and as page image) gives AUROC and best F1 for "Representation (ours)". The paper says "resnet18 or dinoV2" without naming the encoder of the table, so both were planned. Figs. 5 and 6 are bars without numbers.
2. **Criterion** (`docker/CRITERION.txt`, written before any scoring): AUROC and F1 within 3 points of Table I, on both sides, for Real-pi and for the BotFails mean, with the same encoder and labels aligned per episode. Not changed afterwards.
3. **Data.** For BotFails only the camera named in `config.yaml` was fetched (`logitech_2` for the two robothon tasks and screws, `logitech_1` for the rest); all 870 file sizes agree with the server. The labels on Hugging Face equal those in the repository.
4. **Build.** The first build failed because the PyTorch index lacks a build dependency (`flit_core`); fixed by using PyPI together with that index. Run-time limits were `--cpus=2 --memory=24g`.
5. **`main.py` as released** stops in the first step with the default encoder:
   `TypeError: pic should be PIL Image or ndarray. Got <class 'torch.Tensor'>` (`encoder_lerobot.py:127`; the transform contains `ToTensor`, the frames are already tensors). The file imports `to_pil_image` without using it, and a comment in the evaluation path mentions "the original to_pil_image -> ToTensor", so the patch restores that conversion.
   `eval.py` then cannot be imported: `ModuleNotFoundError: No module named 'threshold.conformal_prediction_time_2'` (`conformal_prediction_space_all_2` is missing too). Placeholders that refuse to run were added (`docker/shims/`); the default does not need them.
6. **Authors' pipeline, repaired, default configuration, on the CPU** (65 min): AUROC 0.92, best F1 0.855.
7. **All tasks.** The authors' loop over memory frames is slow with 256 patches, so `docker/fast_eval.py` computes the same `euclidean` score for all memory frames at once. Checks:
   - against the authors' `Memory.compute_distance` on the first frames of each task: relative difference at most 1.6e-5;
   - against the authors' loader and preprocessing on 60 frames: at most 0.05% (ResNet18) and 2.2% (DINOv2), mean 0;
   - against the full output of step 6 (14,560 frames): correlation 0.9997, largest difference 3.8%;
   - a second run on soldering_2 gave identical scores.
8. **Metrics** come from my own code (`docker/score_table.py`) and equal scikit-learn's AUROC on every task.
9. **Extras, not part of the verdict:** other distances and the thresholds (below).

## Result

AUROC / best F1, in %:

| Task | ResNet18 | DINOv2 | Paper, Table I |
| --- | --- | --- | --- |
| domotic_dishTidyUp | 75.31 / 57.24 | 66.58 / 50.45 | |
| domotic_groceriesSorting | 47.72 / 31.94 | 50.11 / 32.08 | |
| domotic_makingCoffee | 74.25 / 53.61 | 84.43 / 65.12 | |
| domotic_pouringCoffee | 92.65 / 82.91 | 92.65 / 84.96 | |
| domotic_setTheTable | 66.23 / 56.66 | 63.51 / 54.47 | |
| domotic_vegetablesAndFruitsSorting | 55.67 / 48.73 | 57.06 / 49.64 | |
| industrial_robothon_buttons | 48.10 / 60.43 | 44.73 / 56.84 | |
| industrial_robothon_hatchAndProbe | 77.15 / 57.79 | 74.09 / 56.83 | |
| industrial_screws_sorting | 68.07 / 78.88 | 57.13 / 79.55 | |
| industrial_soldering | 95.20 / 81.46 | 97.04 / 89.29 | |
| **BotFails mean** | **70.04 / 60.97** | **68.73 / 61.92** | **70.50 / 62.90** (within 3) |
| **Real-pi soldering_2** | **92.40 / 85.83** | **90.31 / 80.36** | **86.72 / 78.29** (not within 3) |

```
resnet18  MEAN real_pi (1 task(s)): AUROC 92.40 (paper 86.72), F1@Opt 85.83 (paper 78.29) -> NOT within 3.0
resnet18  MEAN botfails (10 task(s)): AUROC 70.04 (paper 70.5), F1@Opt 60.97 (paper 62.9) -> within 3.0
dinoV2    MEAN real_pi (1 task(s)): AUROC 90.31 (paper 86.72), F1@Opt 80.36 (paper 78.29) -> NOT within 3.0
dinoV2    MEAN botfails (10 task(s)): AUROC 68.73 (paper 70.5), F1@Opt 61.92 (paper 62.9) -> within 3.0
[demo] RESULT: FAIL
```

For scale, calling every frame anomalous gives F1 49.98 on BotFails (mean) and 63.54 on soldering_2. On groceries, buttons, vegetables and screws the best F1 is within 5 points of that baseline for ResNet18.

**Other distances on soldering_2** (DINOv2, every 8th test frame, 1830 frames; chosen after the verdict, so not a pass):

| Distance | Memory from all 50 episodes | Memory from a random half |
| --- | --- | --- |
| `euclidean` (released default) | 90.25 / 80.43 | 90.14 / 80.60 |
| `euclidean_matrix` (released) | 82.11 / 74.02 | 82.39 / 73.69 |
| Optimal transport, scaled by the standard deviation (paper, eqs. 1-3) | **86.19 / 77.12** | 85.81 / 76.78 |
| Optimal transport, plain Euclidean | 89.47 / 80.44 | 89.31 / 79.96 |

The paper reports 86.72 / 78.29, with a memory built from half of the episodes. Was Table I made with this distance rather than the released default? The numbers fit, but this is not confirmed. (A later test with an exact solver and with the authors' function is in "Test of this branch".) The Sinkhorn solver is mine (100 iterations, regularisation 0.02 of the mean cost; the paper gives no values).

**Thresholds on soldering_2**, the authors' threshold classes on the saved scores, in %. The paper's bars were read by eye. W.Acc uses the paper's formula.

| Threshold | Encoder | TPR | TNR | Acc | W.Acc |
| --- | --- | --- | --- | --- | --- |
| Global conformal, alpha 0.1 (released default) | ResNet18 | 89.6 | 83.0 | 86.3 | 86.1 |
| Global conformal, alpha 0.1 | DINOv2 | 77.0 | 85.9 | 81.5 | 81.8 |
| CP time, alpha 0.2, variant 1 (mean of 20 random splits) | DINOv2 | 30.6 | 98.4 | 64.5 | 66.8 |
| CP time, alpha 0.9, variant 1 (highest Acc of the released list) | DINOv2 | 60.9 | 83.9 | 72.4 | 73.1 |
| Paper, CP time | | ~75 | ~80 | ~77 | ~79 |
| Paper, CP time and space | | ~94 | ~91 | ~92 | ~92 |

The global threshold is not in the paper. The paper does not give alpha for CP time.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/CEA-LIST__FIDeL.git
cd CEA-LIST__FIDeL
docker build -t fidel .
mkdir -p work && chmod 777 work
# Real-pi soldering only (0.9 GB download)
docker run --rm --gpus all -v "$PWD/work:/work" fidel
# and the 10 BotFails tasks (5 GB more, about 2 h on an RTX 3090)
docker run --rm --gpus all -e BOTFAILS=1 -v "$PWD/work:/work" fidel
# the authors' own pipeline (add device=cpu without a GPU)
docker run --rm --gpus all --shm-size=4g -v "$PWD/work/data:/opt/FIDeL/data:ro" fidel \
  python main.py --task_name soldering_2_anomaly
```

With one row only, the script prints `INCOMPLETE`: the verdict needs all 11 tasks.

## Limitations / notes

- **Semantic filter and Fig. 6: not run.** Qwen2.5-VL-7B is open (Apache 2.0), but Fig. 6 is scored against failure labels, and the repository and the dataset contain only anomaly labels. It also builds on the time-and-space threshold, which does not run as released (next point).
- **CP time and space cannot be selected in `eval.py`.** `ConformalPredictionTimeAndSpace.__call__` returns one boolean, while `FailureDetector.anomaly_threshold` unpacks two values: `cannot unpack non-iterable bool object`. The class also has no `param_list`, which `eval.py` reads.
- **`distance_type=optimal_transport` stops** with `'numpy.ndarray' object has no attribute 'clone'` (`compute_ot_distance`). With ResNet18 there is one patch, so it would equal `euclidean`.
- **README command.** With `--labels_dir ../../Labels --score_dir ../results/score`, run from `src/`, the last step prints `Ground truth folder not found` and `main.py` still reports success. The script's default paths work.
- **Weighted accuracy.** The paper defines it as beta TNR + (1 - beta) TPR; `compute_threshold_score.py` computes beta TPR + (1 - beta) TNR, with the same beta. Fig. 5 follows the paper's formula (see "Test of this branch").
- **Label alignment.** `compute_threshold_score.py` cuts the score vector to the size of the labels without using episode lengths, so scores can shift against labels when lengths differ. The effect is small here: BotFails mean 70.16 / 60.41 (ResNet18) and 69.34 / 61.81 (DINOv2) with the script's method; at most 2.4 points of AUROC and 5.7 of F1 on one task.
- `domotic_setTheTable` has 15 test episodes and 14 label files (episode 7 has none); that episode was left out.
- `conformal_prediction_time_all` splits the expert episodes at random without a seed, so its rates change between runs.
- `requirements.txt` has no versions and does not list `av`, needed by the video reader.
- The baselines (logpZ0, lopO, AE, STAC) are not in the repository.
- The GPU was shared, so times are only indicative. The scoring runs were done with the scripts mounted into the image. The final image was then run with its default command in an empty folder (download, both encoders, soldering_2) and gave the same four numbers; its BotFails branch was run on the saved scores and data, not with a new download.

## Reviewer note (2026-12-27)

- AUROC (from ranks) and best F1 (4001 thresholds) were computed again from the saved scores and the authors' label files with separate code: soldering_2 92.40 / 85.82 and
  90.31 / 80.35, BotFails mean 70.04 / 60.96 and 68.73 / 61.92. They agree with the table.
- The criterion file is dated 00:10, before the first scoring run. The optimal transport row was computed after the verdict, is one of ten variants tried, and uses our own solver.
- Read in the source: the two missing threshold modules are imported in `failure_detection_and_recovery.py`, which `eval.py` uses; `weighted_accuracy = beta * TPR + (1 - beta) * TNR`
  with beta the share of normal frames.
- The repository has no licence file on GitHub.
- The result is **partial**: one of the two rows of Table I agrees, the other is better than the paper, and the thresholds and the semantic filter are not confirmed.

## Test of this branch

All runs on the CPU (3 cores, 24 GB). They were made after the verdict and do not change it: **partial**, criterion **FAIL**.

**Changes against the files used above**
- `docker/patches/small_fixes.patch` replaces the earlier patch. For the ResNet18 `TypeError` it now deletes the line `transforms.ToTensor()` in `store_memory_data.py`, instead of converting every frame to a PIL image. `dataset_eval.py` has the same transform without that line. No version of `torchvision.transforms.ToTensor` that accepts tensors was found; only the class of the same name in `torchvision.transforms.v2` lets them pass (tested with 0.20.1). The patch also contains `M_best = torch.from_numpy(Ms[min_idx])` in `compute_ot_distance`, and the memory display without a GPU as before.
- `docker/ot_check.py` is new.

**`main.py` with these edits**, default configuration, `soldering_2`: AUROC 0.92, best F1 0.855, threshold rates TPR 0.893 and TNR 0.824, 80 minutes on 3 cores of a busy computer. The scores (14,560 frames) have a correlation of 0.9997 with those of the earlier patch (largest difference 3.5%) and 0.9999 with `docker/fast_eval.py` (1.5%). With the labels aligned per episode they give 92.39 / 85.90.

**Missing modules.** They are not in the repository (one branch, all 9 commits checked), in issues or pull requests (none), or in other public GitHub code (code search). With the two imports and the two lines in `threshold_mapping` deleted, and without placeholders, `eval.py` can be imported.

**Optimal transport with the authors' function** (`docker/ot_check.py`; DINOv2, memory from a random half of the 50 expert episodes, every 8th test frame, 1830 frames). `compute_ot_distance` uses an exact solver (`ot.emd2`) and the plain Euclidean cost, not the cost of eq. (1), which is scaled by the standard deviation. A second loop, ours, uses the same solver with the scaled cost. The expectation was written before the run: about 89.3 / 80.0 for the authors' function and 85.8 / 76.8 for the scaled cost.

| Distance | AUROC / best F1 |
| --- | --- |
| `optimal_transport`, authors' function with the one-line fix | 89.36 / 79.90 |
| Optimal transport, scaled cost of eq. (1), exact solver | 85.75 / 76.82 |
| `euclidean` (released default), same frames and memory | 90.14 / 80.60 |
| Paper, Table I | 86.72 / 78.29 |

Beforehand, agreement within 1 point in both numbers was asked for to call a distance the likely one of Table I. None reaches this (the scaled cost is 1.0 and 1.5 points away), and all three rows are within 3 to 4 points of the paper. The question stays open. The exact solver confirms the numbers of the earlier Sinkhorn solver (correlation of the scores above 0.9999).
A first run of this script hung after 1650 of the 1830 frames and gave no score. The likely cause, not proven, is the exchange of tensors between the processes. The script was changed: the processes now share only files, and partial scores are kept. On 6 frames the new version gave exactly the numbers of a direct call. The complete run was stopped once by its time limit and continued from the saved parts.

**Fig. 5 from the vector graphics of the PDF.** The bar heights can be read exactly, instead of by eye. Real-pi, "Representation": CP time TPR 75.3, TNR 80.3, Acc 77.8, W.Acc 79.3; CP time and space 94.6, 91.0, 92.8, 91.7; Multi Gaussian 65.5, 85.5, 75.5, 81.5.
- The paper prints W.Acc = beta TNR + (1 - beta) TPR. The script computes beta TPR + (1 - beta) TNR, which is the definition in FAIL-Detect (arXiv 2503.08558), a baseline of the paper.
- With the paper's formula, the two STAC bars give beta = 0.537. This is the share of normal frames in the released `soldering_2` labels (0.534; 0.537 if all episodes are cut to the shortest one, as the script does). So these labels seem to be the ones of the paper.
- The bars of Representation, AE and lopO give beta = 0.80, and those of logpZ0 0.55 and 0.46. The reason is not known. With 0.537 for all methods, CP time and space would have 92.7 and would still be the best.

**`conformal_prediction_time`**, the released class on the saved scores, mean of 20 random splits, TPR / TNR: 43.1 / 83.2 with its default settings (alpha 0.1, variant 2) and DINOv2, 28.6 / 88.1 with ResNet18; the standard deviation is about 10 points. The paper has 75.3 / 80.3. This class and `conformal_prediction_time_and_space` measure how far a calibration score lies below the mean; `conformal_prediction_time_all` uses the absolute value. Like `conformal_prediction_time_and_space`, the class returns one value and has no `param_list`, so `eval.py` cannot use it, although the README names it.

**Table of the project page** (`static/images/Results.png`), AUROC / best F1: domestic tasks 70.50 / 56.25, industrial tasks 70.50 / 72.88. Here: 68.64 / 55.18 and 72.13 / 69.64 (ResNet18), 69.06 / 56.12 and 68.25 / 70.63 (DINOv2).

**Final test from a fresh clone**: image built from the clone, default command, CPU only (3 cores), with the `soldering_2` data copied from the earlier download, not downloaded again. AUROC 92.40, best F1 85.83, the same as above; relative difference to the authors' loop at most 4e-6; 31 minutes on a busy computer. It prints `NOT within 3.0` for Real-pi and `INCOMPLETE`, because the criterion needs all 11 tasks. The BotFails tasks and the GPU were not run again.
