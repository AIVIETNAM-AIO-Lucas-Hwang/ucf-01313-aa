# UCF reproduction and improvement

## UCF replication and self-blended images

[Read the experiment report (PDF, Vietnamese)](documents/report/ucf_paper_sbi.pdf) · [Results by dataset](experiments/05_paper_ucf/results/results.md) · [Training and evaluation code](experiments/05_paper_ucf/README.md)

Adding self-blended images (SBI) changed mean frame ROC AUC by **−0.03 percentage points** across Celeb-DF v2, DFD and DFDC. The 95% paired video bootstrap interval was −1.04 to +0.94 points. This run provides no clear evidence of a generalization gain. The 90.80% target remains unmet.

| Model | Mean frame AUC | Mean frame accuracy |
|---|---:|---:|
| [Published UCF, FF-ALL](https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.pdf) | 85.80% | — |
| DeepfakeBench replication | 75.64% | 64.32% |
| Revised UCF replication | 75.06% | 71.40% |
| Revised UCF + SBI | 75.03% | 71.22% |
| [Exploratory ensemble](experiments/05_paper_ucf/results/ensemble.json) | 76.62% | 72.31% |

Each external dataset has equal weight. The local evaluations use the same 251,077 crops across 8,651 videos. The original paper's exact frame lists were unavailable. We selected each checkpoint by FF++ c23 validation AUC. The ensemble averages both models' logits and was evaluated after inspecting the individual results.

## Experiments

- [Experiment 1](experiments/01_reproduce_ucf/README.md) reproduces UCF. It includes the code, training settings, test results and checkpoint index.
- [Experiment 2](experiments/02_improve_ucf/README.md) describes the proposed pooling and gate, with a prototype and controlled test plan.
- [Experiment 3](experiments/03_ucf_wildcat/README.md) evaluates WILDCAT spatial pooling on frozen UCF features. [PDF report](documents/report/ucf_wildcat.pdf)
- [Experiment 4](experiments/04_train_wildcat/README.md) trains a hybrid head with FF++ mask supervision. [Results](experiments/04_train_wildcat/results/comparison.json)
- [Experiment 5](experiments/05_paper_ucf/README.md) rebuilds the encoders and decoder from the UCF diagrams and tests [Self-Blended Images](https://openaccess.thecvf.com/content/CVPR2022/papers/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.pdf). [Detailed metrics](experiments/05_paper_ucf/results/results.json)
- [Reproduction report](documents/report/ucf_reproduction.pdf) · [LaTeX source](documents/report/ucf_reproduction.tex)

Dataset access and pretrained backbone downloads are described in Experiment 1. DeepfakeBench's source license is included alongside the vendored code.

## Quick start and reproducibility (final project)

**Project:** Reproduction of *UCF: Uncovering Common Features for Generalizable Deepfake Detection* on FaceForensics++ (c23), with cross-dataset evaluation on Celeb-DF v2, DFD, and DFDC. The main improvement experiment integrates Self-Blended Images (SBI) during training. Experiments 01 and 05 correspond to the final presentation.

**Code layout:** `experiments/01_reproduce_ucf/` holds the DeepfakeBench-based reproduction, dataset-preparation scripts and four leave-one-method-out evaluations. `experiments/05_paper_ucf/` holds the reconstructed UCF architecture, SBI pipeline, training and evaluation scripts, tests, logs and result tables. `documents/report/` contains longer research reports. Other numbered experiments are exploratory and are not the main final-project comparison.

**Installation and execution:** A Linux machine with a CUDA GPU and Python 3.10 is recommended. Set up the dependencies from the [DeepfakeBench upstream instructions](https://github.com/SCLBD/DeepfakeBench) and the pinned versions documented in [Experiment 01](experiments/01_reproduce_ucf/README.md). Download the Xception pretrained weights from the linked upstream release. Obtain the datasets from their respective official providers (subject to the datasets' usage/access conditions); raw videos, face crops and checkpoints are **not** committed here.

For the DeepfakeBench-based reproduction, follow the commands in [Experiment 01](experiments/01_reproduce_ucf/README.md): `prepare_data.py`, `prepare_table1.py`, then `bash run_ucf.sh --max_epochs 15 --early_stop`. For the revised model and SBI comparison, follow [Experiment 05](experiments/05_paper_ucf/README.md); point `UCF_DATA` at the prepared dataset root and `UCF_PYTHON` at the correct environment, then run `python data.py`, `python -m unittest -v`, and `bash run.sh`. In that directory, `python report.py` reconstructs the report using existing logs/results; `python ensemble_check.py` performs the separate exploratory ensemble check after predictions are present.

**Datasets and verification:** Training uses FF++ c23; Celeb-DF v2, Google/Jigsaw DeepFakeDetection (DFD), and DFDC are external tests. See dataset counts and split checks in [Experiment 01](experiments/01_reproduce_ucf/README.md) and [Experiment 05](experiments/05_paper_ucf/README.md). Numerical summaries and logs are linked above; experiments require access to the original datasets and pretrained weights, and rerunning GPU training is not an immediate one-command task. The original authors' exact evaluation frame lists were unavailable. The primary comparison has **one training run per condition**, and the observed -0.03-point mean AUC difference is not evidence of a successful overall improvement.
