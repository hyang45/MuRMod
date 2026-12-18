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
DATASET_PREFIX = "MOLM13"
TRAIN_CSV_PATH = "data/m6A_data/csv/MOLM13_train.csv"
TEST_CSV_PATH = "data/m6A_data/csv/MOLM13_test.csv"
FEATURE_DIR = ROOT / "features" / "features_m6A"
TEST_FEATURE_PATH = FEATURE_DIR / f"{DATASET_PREFIX}_test_rinalmo_token_fp16.npy"

RUN_NAME = DATASET_PREFIX

EXPERIMENT_NAME = "m6A"
MODEL_DIR = ROOT / "models" / EXPERIMENT_NAME / RUN_NAME
RESULT_DIR = ROOT / "results" / EXPERIMENT_NAME / RUN_NAME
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
    for k in ["AUC", "AUPR", "ACC", "MCC", "F1", "Recall", "Precision", "Sn", "Sp"]:
        print(f"{k:10s}: {metrics[k]:.4f}")
    print(f"TP={metrics['TP']} TN={metrics['TN']} FP={metrics['FP']} FN={metrics['FN']}")


BASE_DICT = {
    "A": [1, 0, 0, 0],
    "C": [0, 1, 0, 0],
    "G": [0, 0, 1, 0],
    "U": [0, 0, 0, 1],
    "T": [0, 0, 0, 1],
    "N": [0, 0, 0, 0],
}

NCP_DICT = {
    "A": [1.0, 1.0, 1.0],
    "C": [0.0, 1.0, 0.0],
    "G": [1.0, 0.0, 0.0],
    "U": [0.0, 0.0, 1.0],
    "T": [0.0, 0.0, 1.0],
    "N": [0.0, 0.0, 0.0],
}

EIIP_DICT = {
    "A": 0.1260,
    "C": 0.1340,
    "G": 0.0806,
    "U": 0.1335,
    "T": 0.1335,
    "N": 0.0,
}

DINUCS = [
    "AA", "AC", "AG", "AU",
    "CA", "CC", "CG", "CU",
    "GA", "GC", "GG", "GU",
    "UA", "UC", "UG", "UU",
]
DINUC_TO_IDX = {d: i for i, d in enumerate(DINUCS)}

FREE_ENERGY_RAW = {
    "AA": -0.93, "AC": -2.24, "AG": -2.08, "AU": -1.10,
    "CA": -2.11, "CC": -3.26, "CG": -2.36, "CU": -2.08,
    "GA": -2.35, "GC": -3.42, "GG": -3.26, "GU": -2.24,
    "UA": -1.33, "UC": -2.35, "UG": -2.11, "UU": -0.93,
}
_fe_vals = np.asarray([FREE_ENERGY_RAW[d] for d in DINUCS], dtype=np.float32)
_FE_MEAN = float(_fe_vals.mean())
_FE_STD = float(_fe_vals.std() + 1e-8)
FREE_ENERGY = {k: (v - _FE_MEAN) / _FE_STD for k, v in FREE_ENERGY_RAW.items()}


def normalize_seq(seq):
    return str(seq).strip().upper().replace("T", "U")


def read_csv_file(file_path):
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {file_path}")

    df = pd.read_csv(file_path, header=None, names=["seq", "label"])
    df["seq"] = df["seq"].map(normalize_seq)
    df["label"] = df["label"].astype(np.float32)
    lengths = df["seq"].map(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Test CSV has inconsistent sequence lengths: {lengths}")
    return df["seq"].tolist(), df["label"].to_numpy(dtype=np.float32)


def seq_to_onehot(seq):
    seq = normalize_seq(seq)
    arr = [BASE_DICT.get(base, [0, 0, 0, 0]) for base in seq]
    return torch.tensor(arr, dtype=torch.float32).transpose(0, 1)


def seq_to_physchem_np(seq, window_radius=2):
    seq = normalize_seq(seq)
    L = len(seq)

    feats = np.zeros((L, PHYSCH_DIM), dtype=np.float32)
    center = L // 2
    denom = max(center, 1)

    for i, base in enumerate(seq):
        base = base if base in "ACGU" else "N"

        feats[i, 0:3] = np.asarray(NCP_DICT.get(base, NCP_DICT["N"]), dtype=np.float32)
        feats[i, 3] = float(EIIP_DICT.get(base, 0.0))

        if i > 0:
            prev = seq[i - 1] if seq[i - 1] in "ACGU" else "N"
            dinuc = prev + base
            if dinuc in DINUC_TO_IDX:
                feats[i, 4 + DINUC_TO_IDX[dinuc]] = 1.0
                feats[i, 20] = float(FREE_ENERGY[dinuc])

        left = max(0, i - window_radius)
        right = min(L, i + window_radius + 1)
        local = seq[left:right]
        valid = [b for b in local if b in "ACGU"]
        if len(valid) > 0:
            feats[i, 21] = sum(1 for b in valid if b in "GC") / len(valid)
            feats[i, 22] = sum(1 for b in valid if b in "AU") / len(valid)

        feats[i, 23] = (i - center) / denom

    return feats.T


class GenericTestDataset(Dataset):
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

        if len(self.rinalmo) != len(self.labels) or len(self.rinalmo) != len(self.seqs):
            raise ValueError(
                f"Sample count mismatch: features={len(self.rinalmo)}, "
                f"labels={len(self.labels)}, seqs={len(self.seqs)}"
            )

        self.seq_len = self.rinalmo.shape[1]
        self.rinalmo_dim = self.rinalmo.shape[2]
        self.physchem_dim = PHYSCH_DIM

        print(
            f"[Test Dataset] {self.csv_path.name} | N={len(self.labels)} | "
            f"L={self.seq_len} | D={self.rinalmo_dim} | PhysChem={self.physchem_dim}"
        )

        print("[Test Dataset] Precomputing physicochemical features...")
        self.physchem = np.stack([seq_to_physchem_np(s) for s in self.seqs], axis=0).astype(np.float32)

        if self.physchem.shape != (len(self.seqs), self.physchem_dim, self.seq_len):
            raise ValueError(f"PhysChem shape error: {self.physchem.shape}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        onehot = seq_to_onehot(seq)
        rinalmo_feat = torch.tensor(np.array(self.rinalmo[idx], dtype=np.float32), dtype=torch.float32)
        physchem = torch.tensor(self.physchem[idx], dtype=torch.float32)
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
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


def build_meta_features(branch_probs, branches):
    cols = []
    for b in branches:
        cols.append(np.asarray(branch_probs[b], dtype=np.float32).reshape(-1, 1))
    return np.concatenate(cols, axis=1).astype(np.float32)


@torch.no_grad()
def predict_branch(model, loader):
    model.eval()
    all_labels = []
    all_probs = []

    for onehot, rinalmo_feat, physchem, labels in loader:
        onehot = onehot.to(DEVICE, non_blocking=True)
        rinalmo_feat = rinalmo_feat.to(DEVICE, non_blocking=True)
        physchem = physchem.to(DEVICE, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(
                onehot=onehot,
                rinalmo_feat=rinalmo_feat,
                physchem=physchem,
                return_aux=False,
            )
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)

        all_probs.extend(probs.tolist())
        all_labels.extend(labels.numpy().reshape(-1).tolist())

    return np.asarray(all_labels), np.asarray(all_probs)


def main():
    seed_everything(SEED)

    print("=" * 100)
    print("Independent test | TRUE branch-wise probability-only stacking MetaFusion")
    print("Training CSV:", TRAIN_CSV_PATH)
    print("Test CSV:", TEST_CSV_PATH)
    print("Device :", DEVICE)
    print("Model dir :", MODEL_DIR)
    print("Result dir:", RESULT_DIR)
    print("=" * 100)

    meta_path = MODEL_DIR / f"{SPECIES}_meta_classifier.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta-classifier not found: {meta_path}\nRun python train.py first.")

    with open(meta_path, "rb") as f:
        meta_bundle = pickle.load(f)

    meta_clf = meta_bundle["meta_clf"]
    branches = meta_bundle.get("branches", BRANCHES)

    print("Branches:", branches)
    print("Meta-vector = [onehot_prob, physchem_prob, rinalmo_prob]")

    dataset = GenericTestDataset(TEST_CSV_PATH, TEST_FEATURE_PATH)
    loader = make_loader(dataset)
    y_test = dataset.labels.astype(int)
    print("Test label count:", dict(zip(*np.unique(y_test, return_counts=True))))

    branch_probs = {}
    fold_records = []

    for branch_name in branches:
        print("\n" + "#" * 100)
        print(f"Testing branch: {branch_name}")
        print("#" * 100)

        branch_fold_probs = []

        for fold in range(1, N_SPLITS + 1):
            model_path = MODEL_DIR / branch_name / f"{SPECIES}_{branch_name}_fold{fold}_best.pt"
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")

            print("\n" + "=" * 100)
            print(f"Loading {branch_name} fold {fold} model:")
            print(model_path)
            print("=" * 100)

            checkpoint = torch.load(model_path, map_location=DEVICE)
            physchem_dim = int(checkpoint.get("physchem_dim", PHYSCH_DIM))
            branch_repr_dim = int(checkpoint.get("branch_repr_dim", BRANCH_REPR_DIM))
            if branch_repr_dim != BRANCH_REPR_DIM:
                raise ValueError(
                    f"branch_repr_dim mismatch: checkpoint={branch_repr_dim}, test.py={BRANCH_REPR_DIM}"
                )

            model = build_branch_model(branch_name, physchem_dim=physchem_dim)
            model.load_state_dict(checkpoint["model_state_dict"])

            labels, probs = predict_branch(model, loader)
            branch_fold_probs.append(probs.astype(np.float32))

            fold_metrics = compute_metrics(labels, probs, threshold=THRESHOLD)
            print_metrics(f"{SPECIES} {branch_name} Fold {fold} Independent Test", fold_metrics)

            record = {"Species": SPECIES, "Branch": branch_name, "Fold": fold}
            record.update(fold_metrics)
            fold_records.append(record)

        mean_probs = np.stack(branch_fold_probs, axis=0).mean(axis=0).astype(np.float32)

        branch_probs[branch_name] = mean_probs

        branch_metrics = compute_metrics(y_test, mean_probs, threshold=THRESHOLD)
        print_metrics(f"{SPECIES} {branch_name} Independent Test 5-Fold Mean", branch_metrics)

        np.save(RESULT_DIR / f"{SPECIES}_{branch_name}_test_probs_5fold_mean.npy", mean_probs)

    X_meta = build_meta_features(
        branch_probs=branch_probs,
        branches=branches,
    )
    final_probs = meta_clf.predict_proba(X_meta)[:, 1].astype(np.float32)
    final_metrics = compute_metrics(y_test, final_probs, threshold=THRESHOLD)

    print_metrics(f"{SPECIES} Stacking MetaFusion Independent Test", final_metrics)

    np.save(RESULT_DIR / f"{SPECIES}_metafusion_independent_test_probs.npy", final_probs)
    np.save(RESULT_DIR / f"{SPECIES}_metafusion_independent_test_meta_features.npy", X_meta)

    pd.DataFrame(fold_records).to_csv(RESULT_DIR / f"{SPECIES}_branch_independent_test_each_fold.csv", index=False)

    summary_records = []
    for b in branches:
        m = compute_metrics(y_test, branch_probs[b], threshold=THRESHOLD)
        summary_records.append({"Species": SPECIES, "Split": "Independent_Test_5FoldMean", "Model": f"branch_{b}", **m})
    summary_records.append({"Species": SPECIES, "Split": "Independent_Test_5FoldMean", "Model": "stacking_metafusion", **final_metrics})

    summary = pd.DataFrame(summary_records)
    summary.to_csv(RESULT_DIR / f"{SPECIES}_independent_test_summary.csv", index=False)

    print("\n" + "#" * 100)
    print("Independent test finished.")
    print(f"Summary saved to: {RESULT_DIR / f'{SPECIES}_independent_test_summary.csv'}")
    print("#" * 100)


if __name__ == "__main__":
    main()
