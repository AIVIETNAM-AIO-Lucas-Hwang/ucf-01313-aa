# Experiment 1 · Reproduce UCF

We trained the public UCF implementation on FF++ c23 and evaluated the selected checkpoints on DFDC, Celeb-DF v2, and DFD. [UCF paper](https://arxiv.org/pdf/2304.13949) · [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench)

## Data and model

We used the official FF++ split. The training set has 3,596 videos and 114,884 face crops. The loader reads RGB PNG crops at 256 × 256 and forms batches with 16 real and 16 fake images. FF-ALL uses all four forgery types. Each FF-wo setting removes one type from training and validation. The three external tests share 251,077 face crops. Counts and input checks are in [data](data).

UCF uses separate Xception encoders for content and forgery features. The common forgery head gives the real/fake score. The method-specific head and reconstruction decoder support training. The vendored DeepfakeBench source includes its license and pinned revision. Local changes configure the crop manifests and FF++ validation, return the computed fake probability for evaluation, and add early stopping.

## Run the experiment

Use Python 3.10 with the DeepfakeBench dependencies and CUDA PyTorch. The recorded environment used PyTorch 2.3.1 with CUDA 12.1, torchvision 0.18.1, and Albumentations 1.0.1. See the [upstream setup instructions](https://github.com/SCLBD/DeepfakeBench/tree/f188b1c105465e2e5377eb536a95022ae0e4522d#2-download-data) for data access and dependencies.

Prepare the archived RGB crops and source JSON data using `prepare_data.py`. Its first argument points to the dataset directory with `rgb/`, `prepared/dataset_json/`, and `DFDC.zip`. Its second argument points to the DFDC test directory containing `frames/`. Put the ImageNet Xception file `xception-b5690688.pth` from the [upstream backbone archive](https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.0/pretrained.zip) in `DeepfakeBench/training/pretrained/`.

From this experiment directory, with the training Python environment active:

```sh
export UCF_PYTHON="$(command -v python)"
python prepare_data.py /path/to/datasets /path/to/DFDC/test
python prepare_table1.py
bash run_ucf.sh --max_epochs 15 --early_stop
```

The runs use Adam at 0.0002, ImageNet initialization, seed 1024, and a 15-epoch limit. Early stopping can start after six epochs and uses FF++ validation AUC with patience three and a minimum gain of 0.001. `run_table1.py <output-directory>` trains and evaluates the four FF-wo settings. Its final table calculation reads the original FF-ALL metrics from `runs/ucf_2026-12-01-19-24-36/benchmark_metrics.json`. The [FF-ALL record](results/table1.json) provides that reference for this backup.

## Results

Frame-level ROC AUC on the three external datasets.
| Training setting | Epochs | DFDC | Celeb-DF v2 | DFD |
|---|---:|---:|---:|---:|
| FF-ALL | 6 | 0.7106 | 0.7174 | 0.8411 |
| FF-wo-DF | 6 | 0.6587 | 0.6576 | 0.7109 |
| FF-wo-F2F | 6 | 0.7289 | 0.7222 | 0.7820 |
| FF-wo-FS | 7 | 0.6828 | 0.6996 | 0.8345 |
| FF-wo-NT | 7 | 0.7079 | 0.6320 | 0.7684 |

The mean across all 15 scores is **0.7236**. FF-ALL averages **0.7564**. The official released DeepfakeBench UCF checkpoint averages **0.7747** on our same test crops. The authors' ICCV FF-ALL row averages **0.8580**. See the [checkpoint comparison](results/checkpoint_comparison.json) and the [full report](../../documents/report/ucf_reproduction.pdf). The FF++ c40 test score is pending.

The five selected models are stored in the [private Hugging Face checkpoint repository](https://huggingface.co/lucashwang0102/ucf-01313-aa-checkpoints). They are indexed in [checkpoints.json](results/checkpoints.json) with their variant, target Hugging Face artifact path, byte count and SHA-256. The checkpoint path for each variant ends in `best.pt`.
