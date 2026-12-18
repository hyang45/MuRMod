# MuRMod

MuRMod predicts RNA modification sites from sequence windows centered on candidate sites. Three branches use one-hot encoding, physicochemical and positional features, and frozen RiNALMo representations. A logistic regression model combines the out-of-fold predictions of the three branches. Each benchmark uses a separately trained model.

## Environment

Use the Python environment described in the [RiNALMo repository](https://github.com/lbcb-sci/RiNALMo). MuRMod also imports PyTorch, NumPy, pandas, scikit-learn and tqdm. In the activated environment, install any missing packages and check the imports.

```bash
python -m pip install numpy pandas scikit-learn tqdm
python -c "import torch, numpy, pandas, sklearn, tqdm"
```

A CUDA-capable GPU is recommended for extracting features and training. The scripts select the CPU when CUDA is unavailable.

## Download RiNALMo separately

Download the [RiNALMo source code](https://github.com/lbcb-sci/RiNALMo) and the pretrained Giga checkpoint `rinalmo_giga_pretrained.pt` from [Zenodo](https://zenodo.org/records/15043668). This repository includes neither the RiNALMo weights nor trained MuRMod checkpoints.

In `extract_rinalmo.py`, set the path in `sys.path.insert` to your RiNALMo checkout and set `local_weight` to the downloaded checkpoint. The script uses the `giga-v1` model. It creates a symbolic link at `~/.cache/rinalmo_pretrained/giga-v1.pt` if that file is absent. Check that any existing link points to the intended checkpoint.

## Datasets

The 17 benchmarks are organized by modification. Each CSV has two columns without a header, containing a sequence and a binary label. Training and test files use the names `<prefix>_train.csv` and `<prefix>_test.csv`. The m7G dataset also includes `m7G_valid.csv`.

| Folder | Dataset prefixes |
| --- | --- |
| `data/ac4C_data/` | ac4C |
| `data/m5C_data/` | m5C |
| `data/m7G_data/` | m7G |
| `data/PseU_data/` | hg38, mm10, sacCer3 |
| `data/m6A_data/` | A549, brain, CD8T, HCT116, HEK293, HEK293T, HeLa, HepG2, kidney, liver, MOLM13 |

## Run one benchmark

Run commands from the repository root. The scripts retain the original local path settings. **Set the CSV paths before running.** For example, the MOLM13 files are directly in `data/m6A_data/`. Use these values in each script that defines the corresponding setting.

```python
DATASET_PREFIX = "MOLM13"
TRAIN_CSV_PATH = "data/m6A_data/MOLM13_train.csv"
TEST_CSV_PATH = "data/m6A_data/MOLM13_test.csv"
FEATURE_DIR = ROOT / "features" / "features_m6A"
EXPERIMENT_NAME = "m6A"
```

1. Configure `extract_rinalmo.py`, `train.py` and `test.py` for the same prefix, paths and feature directory. Keep the experiment name consistent between training and testing.
2. Extract per-token representations, train the three branches and the stacking classifier, then evaluate on the held-out test set.

```bash
python extract_rinalmo.py
python train.py
python test.py
```

The extractor writes feature arrays to `features/`. If the sequences or row order change, regenerate the corresponding arrays in a fresh feature directory. Training writes five-fold branch checkpoints and a fitted meta-classifier to `models/<experiment>/<prefix>/`. Independent test metrics and probabilities are saved under `results/<experiment>/<prefix>/`.

## Additional m7G validation

Select `m7G` as the dataset prefix and experiment name, and use `features/features_m7G` as the feature directory. Set the training and test paths to `data/m7G_data/m7G_train.csv` and `data/m7G_data/m7G_test.csv`. Enable `VAL_CSV_PATH = "data/m7G_data/m7G_valid.csv"` in the extractor before feature extraction.

In `validate_m7G.py`, set `TRAIN_CSV_PATH` and `VALID_CSV_PATH` to the corresponding prefixed CSV filenames. Set `VALID_FEATURE_PATH` to `FEATURE_DIR / "m7G_val_rinalmo_token_fp16.npy"` to match the extractor's filename. After training the m7G model, run the validation script.

```bash
python validate_m7G.py
```
