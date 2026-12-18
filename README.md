# MuRMod

A stacking model for predicting RNA modification sites from RNA sequences.

## Repository

- `train.py` trains the three branches and the stacking classifier.
- `test.py` evaluates the model on an independent test set.
- `extract_rinalmo.py` extracts RiNALMo features.
- `model.py` defines the neural networks.
- `validate_m7G.py` evaluates the model on the separate m7G validation set.
- `data/` contains 17 datasets covering ac4C, m5C, m7G, m6A and PseU.

## Environment

Follow the [RiNALMo installation instructions](https://github.com/lbcb-sci/RiNALMo#installation) to set up Python and PyTorch. Install the remaining packages in the same environment.

~~~bash
conda activate rinalmo
python -m pip install pandas numpy scikit-learn tqdm
~~~

For GPU support, use a PyTorch build that matches your CUDA version.

## Data and configuration

Each CSV file has two columns and no header.

~~~text
sequence,label
~~~

The scripts default to the m6A MOLM13 dataset. Before running them, set the CSV paths in `extract_rinalmo.py`, `train.py` and `test.py` to match the files in this repository.

~~~python
TRAIN_CSV_PATH = "data/m6A_data/MOLM13_train.csv"
TEST_CSV_PATH = "data/m6A_data/MOLM13_test.csv"
~~~

For another dataset, update the dataset prefix, CSV paths, feature directory and experiment name wherever they appear in these scripts.

## Usage

Download RiNALMo and its pretrained weights as described below. Run the following commands from the MuRMod repository root.

~~~bash
# Extract RiNALMo features
python extract_rinalmo.py

# Train
python train.py

# Evaluate
python test.py
~~~

Features and trained models are saved in `features/` and `models/`. The test summary is saved as `results/<experiment>/<prefix>/<prefix>_independent_test_summary.csv`.

For m7G validation, enable `VAL_CSV_PATH = "data/m7G_data/m7G_valid.csv"` before extracting features. In `validate_m7G.py`, use `m7G_train.csv` and `m7G_valid.csv` under `data/m7G_data/` and set `VALID_FEATURE_PATH = FEATURE_DIR / "m7G_val_rinalmo_token_fp16.npy"`. Run `python validate_m7G.py` after training.

## RiNALMo

Download the [official RiNALMo implementation](https://github.com/lbcb-sci/RiNALMo) and the [Giga pretrained weights](https://zenodo.org/records/15043668/files/rinalmo_giga_pretrained.pt) separately. In `extract_rinalmo.py`, point `sys.path.insert` to your local RiNALMo directory and `local_weight` to the downloaded checkpoint.
