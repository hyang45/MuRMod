import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    matthews_corrcoef,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from model import BranchPredictor


ROOT = Path(__file__).resolve().parent

# Dataset configuration.
DATASET_PREFIX = "m7G"
TRAIN_CSV_PATH = "data/m7G_data/train.csv"
VALID_CSV_PATH = "data/m7G_data/valid.csv"
FEATURE_DIR = ROOT / "features" / "features_m7G"
VALID_FEATURE_PATH = FEATURE_DIR / f"{DATASET_PREFIX}_valid_rinalmo_token_fp16.npy"

RUN_NAME = DATASET_PREFIX

EXPERIMENT_NAME = "m7G"
MODEL_DIR = ROOT / "models" / EXPERIMENT_NAME / RUN_NAME
RESULT_DIR = ROOT / "results" / EXPERIMENT_NAME / RUN_NAME / "validation"
SPECIES = RUN_NAME
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 2000
N_SPLITS = 5
BATCH_SIZE = 64
NUM_WORKERS = 4
THRESHOLD = 0.5

RINALMO_DIM = 1280
HIDDEN_DIM = 80
RINALMO_MID_DIM = 320
LSTM_HIDDEN = 128
DROPOUT = 0.30
PHYSCH_DIM = 24
ATTN_HEADS = 8
BRANCH_REPR_DIM = 128

BRANCHES = ["onehot", "physchem", "rinalmo"]


def seed_everything(seed=2000):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def compute_metrics(labels, probs, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)
    preds = (probs >= threshold).astype(int)

    auc = roc_auc_score(labels, probs)
    aupr = average_precision_score(labels, probs)
    acc = accuracy_score(labels, preds)
    mcc = matthews_corrcoef(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    sn = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "AUC": auc,
        "AUPR": aupr,
        "ACC": acc,
        "MCC": mcc,
        "F1": f1,
        "Recall": recall,
        "Precision": precision,
        "Sn": sn,
        "Sp": sp,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def print_metrics(title, metrics):
    print(f"\n======== {title} ========")
    for key in ["AUC", "AUPR", "ACC", "MCC", "F1", "Recall", "Precision", "Sn", "Sp"]:
        print(f"{key:10s}: {metrics[key]:.4f}")
    print(f"TP={metrics['TP']} TN={metrics['TN']} FP={metrics['FP']} FN={metrics['FN']}")


BASE_DICT = {
    "A": [1, 0, 0, 0], "C": [0, 1, 0, 0], "G": [0, 0, 1, 0],
    "U": [0, 0, 0, 1], "T": [0, 0, 0, 1], "N": [0, 0, 0, 0],
}
NCP_DICT = {
    "A": [1.0, 1.0, 1.0], "C": [0.0, 1.0, 0.0], "G": [1.0, 0.0, 0.0],
    "U": [0.0, 0.0, 1.0], "T": [0.0, 0.0, 1.0], "N": [0.0, 0.0, 0.0],
}
EIIP_DICT = {"A": 0.1260, "C": 0.1340, "G": 0.0806, "U": 0.1335, "T": 0.1335, "N": 0.0}
DINUCS = [
    "AA", "AC", "AG", "AU", "CA", "CC", "CG", "CU",
    "GA", "GC", "GG", "GU", "UA", "UC", "UG", "UU",
]
DINUC_TO_IDX = {dinuc: index for index, dinuc in enumerate(DINUCS)}
FREE_ENERGY_RAW = {
    "AA": -0.93, "AC": -2.24, "AG": -2.08, "AU": -1.10,
    "CA": -2.11, "CC": -3.26, "CG": -2.36, "CU": -2.08,
    "GA": -2.35, "GC": -3.42, "GG": -3.26, "GU": -2.24,
    "UA": -1.33, "UC": -2.35, "UG": -2.11, "UU": -0.93,
}
_fe_values = np.asarray([FREE_ENERGY_RAW[dinuc] for dinuc in DINUCS], dtype=np.float32)
_fe_mean = float(_fe_values.mean())
_fe_std = float(_fe_values.std() + 1e-8)
FREE_ENERGY = {key: (value - _fe_mean) / _fe_std for key, value in FREE_ENERGY_RAW.items()}


def normalize_seq(seq):
    return str(seq).strip().upper().replace("T", "U")


def read_csv_file(file_path):
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Validation CSV not found: {file_path}")

    df = pd.read_csv(file_path, header=None, names=["seq", "label"])
    df["seq"] = df["seq"].map(normalize_seq)
    df["label"] = df["label"].astype(np.float32)
    lengths = df["seq"].map(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Validation CSV has inconsistent sequence lengths: {lengths}")
    return df["seq"].tolist(), df["label"].to_numpy(dtype=np.float32)


def seq_to_onehot(seq):
    arr = [BASE_DICT.get(base, BASE_DICT["N"]) for base in normalize_seq(seq)]
    return torch.tensor(arr, dtype=torch.float32).transpose(0, 1)


def seq_to_physchem_np(seq, window_radius=2):
    seq = normalize_seq(seq)
    length = len(seq)
    feats = np.zeros((length, PHYSCH_DIM), dtype=np.float32)
    center = length // 2
    denom = max(center, 1)

    for index, base in enumerate(seq):
        base = base if base in "ACGU" else "N"
        feats[index, 0:3] = np.asarray(NCP_DICT[base], dtype=np.float32)
        feats[index, 3] = float(EIIP_DICT[base])

        if index > 0:
            previous = seq[index - 1] if seq[index - 1] in "ACGU" else "N"
            dinuc = previous + base
            if dinuc in DINUC_TO_IDX:
                feats[index, 4 + DINUC_TO_IDX[dinuc]] = 1.0
                feats[index, 20] = float(FREE_ENERGY[dinuc])

        left = max(0, index - window_radius)
        right = min(length, index + window_radius + 1)
        valid = [nucleotide for nucleotide in seq[left:right] if nucleotide in "ACGU"]
        if valid:
            feats[index, 21] = sum(nucleotide in "GC" for nucleotide in valid) / len(valid)
            feats[index, 22] = sum(nucleotide in "AU" for nucleotide in valid) / len(valid)
        feats[index, 23] = (index - center) / denom

    return feats.T


class ValidationDataset(Dataset):
    def __init__(self, csv_path, feature_path):
        self.csv_path = Path(csv_path)
        self.feat_path = Path(feature_path)
        if not self.feat_path.exists():
            raise FileNotFoundError(
                f"RiNALMo feature cache not found: {self.feat_path}\n"
                "Run python extract_rinalmo.py first."
            )

        self.rinalmo = np.load(self.feat_path, mmap_mode="r")
        self.seqs, self.labels = read_csv_file(self.csv_path)
        if len(self.rinalmo) != len(self.seqs):
            raise ValueError(f"Sample count mismatch: features={len(self.rinalmo)}, seqs={len(self.seqs)}")

        self.seq_len = self.rinalmo.shape[1]
        self.rinalmo_dim = self.rinalmo.shape[2]
        print(f"[Validation Dataset] {self.csv_path.name} | N={len(self.labels)} | L={self.seq_len} | D={self.rinalmo_dim}")
        print("[Validation Dataset] Precomputing physicochemical features...")
        self.physchem = np.stack([seq_to_physchem_np(seq) for seq in self.seqs], axis=0).astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        onehot = seq_to_onehot(self.seqs[index])
        rinalmo_feat = torch.tensor(np.array(self.rinalmo[index], dtype=np.float32), dtype=torch.float32)
        physchem = torch.tensor(self.physchem[index], dtype=torch.float32)
        label = torch.tensor([self.labels[index]], dtype=torch.float32)
        return onehot, rinalmo_feat, physchem, label


def make_loader(dataset):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def build_branch_model(branch_name, physchem_dim=PHYSCH_DIM):
    return BranchPredictor(
        branch_name=branch_name,
        rinalmo_dim=RINALMO_DIM,
        hidden_dim=HIDDEN_DIM,
        rinalmo_mid_dim=RINALMO_MID_DIM,
        lstm_hidden=LSTM_HIDDEN,
        physchem_dim=physchem_dim,
        attn_heads=ATTN_HEADS,
        branch_repr_dim=BRANCH_REPR_DIM,
        dropout=DROPOUT,
    ).to(DEVICE)


@torch.no_grad()
def predict_branch(model, loader):
    model.eval()
    labels_all = []
    probs_all = []
    for onehot, rinalmo_feat, physchem, labels in loader:
        onehot = onehot.to(DEVICE, non_blocking=True)
        rinalmo_feat = rinalmo_feat.to(DEVICE, non_blocking=True)
        physchem = physchem.to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(onehot=onehot, rinalmo_feat=rinalmo_feat, physchem=physchem, return_aux=False)
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        labels_all.extend(labels.numpy().reshape(-1).tolist())
        probs_all.extend(probs.tolist())
    return np.asarray(labels_all), np.asarray(probs_all)


def main():
    seed_everything(SEED)
    print("=" * 100)
    print("Validation | Branch-wise probability-only stacking MetaFusion")
    print("Training CSV:", TRAIN_CSV_PATH)
    print("Validation CSV:", VALID_CSV_PATH)
    print("Validation features:", VALID_FEATURE_PATH)
    print("Device:", DEVICE)
    print("Model dir:", MODEL_DIR)
    print("Result dir:", RESULT_DIR)
    print("=" * 100)

    meta_path = MODEL_DIR / f"{SPECIES}_meta_classifier.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta-classifier not found: {meta_path}\nRun python train.py first.")
    with open(meta_path, "rb") as file:
        meta_bundle = pickle.load(file)
    meta_clf = meta_bundle["meta_clf"]
    branches = meta_bundle.get("branches", BRANCHES)

    dataset = ValidationDataset(VALID_CSV_PATH, VALID_FEATURE_PATH)
    loader = make_loader(dataset)
    labels = dataset.labels.astype(int)
    print("Validation label count:", dict(zip(*np.unique(labels, return_counts=True))))

    branch_probs = {}
    fold_records = []
    for branch_name in branches:
        print(f"\nTesting branch on validation set: {branch_name}")
        fold_probs = []
        for fold in range(1, N_SPLITS + 1):
            model_path = MODEL_DIR / branch_name / f"{SPECIES}_{branch_name}_fold{fold}_best.pt"
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            checkpoint = torch.load(model_path, map_location=DEVICE)
            physchem_dim = int(checkpoint.get("physchem_dim", PHYSCH_DIM))
            branch_repr_dim = int(checkpoint.get("branch_repr_dim", BRANCH_REPR_DIM))
            if branch_repr_dim != BRANCH_REPR_DIM:
                raise ValueError(f"branch_repr_dim mismatch: checkpoint={branch_repr_dim}, validate.py={BRANCH_REPR_DIM}")
            model = build_branch_model(branch_name, physchem_dim=physchem_dim)
            model.load_state_dict(checkpoint["model_state_dict"])
            _, probs = predict_branch(model, loader)
            fold_probs.append(probs.astype(np.float32))
            metrics = compute_metrics(labels, probs, THRESHOLD)
            print_metrics(f"{SPECIES} {branch_name} Fold {fold} Validation", metrics)
            fold_records.append({"Dataset": SPECIES, "Branch": branch_name, "Fold": fold, **metrics})

        mean_probs = np.stack(fold_probs, axis=0).mean(axis=0).astype(np.float32)
        branch_probs[branch_name] = mean_probs
        metrics = compute_metrics(labels, mean_probs, THRESHOLD)
        print_metrics(f"{SPECIES} {branch_name} Validation 5-Fold Mean", metrics)
        np.save(RESULT_DIR / f"{SPECIES}_{branch_name}_valid_probs_5fold_mean.npy", mean_probs)

    meta_features = np.column_stack([branch_probs[branch] for branch in branches]).astype(np.float32)
    final_probs = meta_clf.predict_proba(meta_features.astype(np.float32))[:, 1].astype(np.float32)
    final_metrics = compute_metrics(labels, final_probs, THRESHOLD)
    print_metrics(f"{SPECIES} Stacking MetaFusion Validation", final_metrics)

    np.save(RESULT_DIR / f"{SPECIES}_metafusion_validation_probs.npy", final_probs)
    np.save(RESULT_DIR / f"{SPECIES}_metafusion_validation_meta_features.npy", meta_features)
    pd.DataFrame(fold_records).to_csv(RESULT_DIR / f"{SPECIES}_branch_validation_each_fold.csv", index=False)

    summary_records = []
    for branch_name in branches:
        summary_records.append({
            "Dataset": SPECIES,
            "Split": "Validation_5FoldMean",
            "Model": f"branch_{branch_name}",
            **compute_metrics(labels, branch_probs[branch_name], THRESHOLD),
        })
    summary_records.append({
        "Dataset": SPECIES,
        "Split": "Validation_5FoldMean",
        "Model": "stacking_metafusion",
        **final_metrics,
    })
    summary_path = RESULT_DIR / f"{SPECIES}_validation_summary.csv"
    pd.DataFrame(summary_records).to_csv(summary_path, index=False)
    print(f"\nValidation finished. Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
