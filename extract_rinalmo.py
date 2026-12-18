import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, "/home/hyang/lmo/RiNALMo")

from rinalmo.pretrained import get_pretrained_model


BATCH_SIZE = 4
HIDDEN_DIM = 1280

# Dataset configuration.
DATASET_PREFIX = "MOLM13"
TRAIN_CSV_PATH = "data/m6A_data/csv/MOLM13_train.csv"
# VAL_CSV_PATH = "data/m7G_data/valid.csv"
TEST_CSV_PATH = "data/m6A_data/csv/MOLM13_test.csv"
FEATURE_DIR = ROOT / "features" / "features_m6A"


def ensure_weight_cache():
    """Link local RiNALMo weights to the default cache path."""
    local_weight = Path("/home/hyang/lmo/RiNALMo/weights/rinalmo_giga_pretrained.pt")
    cache_dir = Path.home() / ".cache" / "rinalmo_pretrained"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_weight = cache_dir / "giga-v1.pt"

    if not local_weight.exists():
        raise FileNotFoundError(f"RiNALMo weights not found: {local_weight}")

    if cache_weight.exists():
        return

    try:
        os.symlink(local_weight, cache_weight)
        print(f"[OK] Created weight symlink: {cache_weight} -> {local_weight}")
    except Exception:
        raise RuntimeError(
            f"Unable to create the weight symlink. Check:\n"
            f"{local_weight}\n"
            f"Cache location:\n"
            f"{cache_weight}"
        )


def normalize_seq(seq):
    return str(seq).strip().upper().replace("T", "U")


def read_csv_file(file_path):
    df = pd.read_csv(file_path, header=None, names=["seq", "label"])
    df["seq"] = df["seq"].map(normalize_seq)
    df["label"] = df["label"].astype(int)

    lengths = df["seq"].map(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Sequences have inconsistent lengths in {file_path}: {lengths}")

    seq_len = int(lengths[0])
    return df, seq_len


@torch.no_grad()
def extract_one_file(model, alphabet, file_path, feature_path, split_name, device):
    df, seq_len = read_csv_file(file_path)

    seqs = df["seq"].tolist()
    labels = df["label"].values.astype(np.int64)
    n = len(seqs)

    feat_path = Path(feature_path)
    feat_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"Input: {file_path}")
    print(f"Samples: {n}")
    print(f"Sequence length: {seq_len}")
    print(f"Output: {feat_path}")
    print("=" * 80)

    if feat_path.exists():
        arr = np.load(feat_path, mmap_mode="r")
        if arr.shape == (n, seq_len, HIDDEN_DIM):
            print(f"[Skip] Existing cache has the expected shape: {feat_path}")
            return
        else:
            print(f"[Warning] Existing feature shape is {arr.shape}; re-extracting.")

    feat_arr = np.lib.format.open_memmap(
        feat_path,
        mode="w+",
        dtype=np.float16,
        shape=(n, seq_len, HIDDEN_DIM),
    )

    model.eval()

    for start in tqdm(range(0, n, BATCH_SIZE), desc=f"Extract {split_name}"):
        end = min(start + BATCH_SIZE, n)
        batch_seqs = seqs[start:end]

        tokens = torch.tensor(
            alphabet.batch_tokenize(batch_seqs),
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(tokens)

        rep = outputs["representation"]

        rep = rep[:, 1:-1, :]

        if rep.shape[1] != seq_len:
            raise RuntimeError(
                f"Length mismatch: input={seq_len}, RiNALMo={rep.shape[1]}"
            )

        feat_arr[start:end] = rep.detach().cpu().numpy().astype(np.float16)

        del tokens, outputs, rep

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    feat_arr.flush()

    print(f"[Done] {feat_path}")
    print(f"[Shape] {(n, seq_len, HIDDEN_DIM)}")


def main():
    ensure_weight_cache()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("RiNALMo feature extraction")
    print("Project root:", ROOT)
    print("Device:", device)
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Batch size:", BATCH_SIZE)
    print("=" * 80)

    print("\nLoading RiNALMo giga-v1...")
    model, alphabet = get_pretrained_model(model_name="giga-v1")
    model = model.to(device)
    model.eval()
    print("RiNALMo loaded.")

    train_feature_path = FEATURE_DIR / f"{DATASET_PREFIX}_train_rinalmo_token_fp16.npy"
    test_feature_path = FEATURE_DIR / f"{DATASET_PREFIX}_test_rinalmo_token_fp16.npy"

    extract_one_file(model, alphabet, TRAIN_CSV_PATH, train_feature_path, "train", device)

    val_csv_path = globals().get("VAL_CSV_PATH")
    if val_csv_path:
        val_feature_path = FEATURE_DIR / f"{DATASET_PREFIX}_val_rinalmo_token_fp16.npy"
        extract_one_file(model, alphabet, val_csv_path, val_feature_path, "val", device)

    extract_one_file(model, alphabet, TEST_CSV_PATH, test_feature_path, "test", device)

    print("\nRiNALMo feature extraction completed.")


if __name__ == "__main__":
    main()
