import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import BranchPredictor


ROOT = Path(__file__).resolve().parent

# Dataset configuration.
DATASET_PREFIX = "MOLM13"
TRAIN_CSV_PATH = "data/m6A_data/csv/MOLM13_train.csv"
FEATURE_DIR = ROOT / "features" / "features_m6A"
TRAIN_FEATURE_PATH = FEATURE_DIR / f"{DATASET_PREFIX}_train_rinalmo_token_fp16.npy"

RUN_NAME = DATASET_PREFIX

EXPERIMENT_NAME = "m6A"
MODEL_DIR = ROOT / "models" / EXPERIMENT_NAME / RUN_NAME
RESULT_DIR = ROOT / "results" / EXPERIMENT_NAME / RUN_NAME
SPECIES = RUN_NAME

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 2000
N_SPLITS = 5

EPOCHS = 50
PATIENCE = 10

BATCH_SIZE = 64
NUM_WORKERS = 4

LR = 1e-4
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5

RINALMO_DIM = 1280
HIDDEN_DIM = 80
RINALMO_MID_DIM = 320
LSTM_HIDDEN = 128
DROPOUT = 0.30
PHYSCH_DIM = 24
ATTN_HEADS = 8
BRANCH_REPR_DIM = 128
META_C = 1.0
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
        raise FileNotFoundError(f"Training CSV not found: {file_path}")

    df = pd.read_csv(file_path, header=None, names=["seq", "label"])
    df["seq"] = df["seq"].map(normalize_seq)
    df["label"] = df["label"].astype(np.float32)
    lengths = df["seq"].map(len).unique()
    if len(lengths) != 1:
        raise ValueError(f"Training CSV has inconsistent sequence lengths: {lengths}")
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


class GenericTrainDataset(Dataset):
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
            f"[Train Dataset] {self.csv_path.name} | N={len(self.labels)} | "
            f"L={self.seq_len} | D={self.rinalmo_dim} | PhysChem={self.physchem_dim}"
        )

        print("[Train Dataset] Precomputing physicochemical features...")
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


def make_loader(dataset, indices=None, shuffle=False):
    if indices is not None:
        dataset = Subset(dataset, indices)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def build_pos_weight(labels):
    labels = np.asarray(labels).astype(int)
    pos = np.sum(labels == 1)
    neg = np.sum(labels == 0)
    if pos == 0:
        return torch.tensor([1.0], dtype=torch.float32, device=DEVICE)
    return torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)


def build_branch_model(branch_name, dataset):
    return BranchPredictor(
        branch_name=branch_name,
        rinalmo_dim=RINALMO_DIM,
        hidden_dim=HIDDEN_DIM,
        rinalmo_mid_dim=RINALMO_MID_DIM,
        lstm_hidden=LSTM_HIDDEN,
        physchem_dim=dataset.physchem_dim,
        attn_heads=ATTN_HEADS,
        branch_repr_dim=BRANCH_REPR_DIM,
        dropout=DROPOUT,
    ).to(DEVICE)


def build_meta_features(branch_probs):
    """Build probability features for meta fusion."""
    cols = []
    for b in BRANCHES:
        cols.append(np.asarray(branch_probs[b], dtype=np.float32).reshape(-1, 1))
    return np.concatenate(cols, axis=1).astype(np.float32)


def meta_feature_names():
    return [f"{b}_prob" for b in BRANCHES]


def train_one_epoch_branch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss = 0.0
    total_n = 0

    for onehot, rinalmo_feat, physchem, labels in loader:
        onehot = onehot.to(DEVICE, non_blocking=True)
        rinalmo_feat = rinalmo_feat.to(DEVICE, non_blocking=True)
        physchem = physchem.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(onehot=onehot, rinalmo_feat=rinalmo_feat, physchem=physchem)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_n += bs

    return total_loss / max(total_n, 1)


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
    print("Five-fold CV training | TRUE branch-wise stacking MetaFusion")
    print("Pipeline: independent branches -> OOF probabilities only -> Logistic Regression meta-classifier")
    print("Training CSV:", TRAIN_CSV_PATH)
    print("Device :", DEVICE)
    print("Branches:", BRANCHES)
    print("Model dir :", MODEL_DIR)
    print("Result dir:", RESULT_DIR)
    print("=" * 100)

    dataset = GenericTrainDataset(TRAIN_CSV_PATH, TRAIN_FEATURE_PATH)
    y = dataset.labels.astype(int)
    print("Label count:", dict(zip(*np.unique(y, return_counts=True))))

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(np.zeros(len(y)), y))

    oof_probs = {b: np.zeros(len(dataset), dtype=np.float32) for b in BRANCHES}

    fold_records = []
    epoch_records = []

    for branch_name in BRANCHES:
        branch_dir = MODEL_DIR / branch_name
        branch_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "#" * 100)
        print(f"Training branch: {branch_name}")
        print("#" * 100)

        for fold, (train_idx, val_idx) in enumerate(splits, start=1):
            print("\n" + "=" * 100)
            print(f"[{SPECIES}][{branch_name}] Fold {fold}/{N_SPLITS}")
            print("=" * 100)

            train_loader = make_loader(dataset, indices=train_idx, shuffle=True)
            val_loader = make_loader(dataset, indices=val_idx, shuffle=False)

            model = build_branch_model(branch_name, dataset)
            pos_weight = build_pos_weight(y[train_idx])
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

            optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
            scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

            best_auc = -1.0
            best_epoch = 0
            patience_counter = 0
            best_model_path = branch_dir / f"{SPECIES}_{branch_name}_fold{fold}_best.pt"

            for epoch in range(1, EPOCHS + 1):
                train_loss = train_one_epoch_branch(model, train_loader, criterion, optimizer, scaler)
                val_labels, val_probs = predict_branch(model, val_loader)
                val_metrics = compute_metrics(val_labels, val_probs, threshold=THRESHOLD)

                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]

                print(
                    f"[{SPECIES}][{branch_name}][Fold {fold}] "
                    f"Epoch {epoch:03d}/{EPOCHS} | Loss {train_loss:.5f} | "
                    f"Val AUC {val_metrics['AUC']:.4f} | Val AUPR {val_metrics['AUPR']:.4f} | "
                    f"Val MCC {val_metrics['MCC']:.4f} | Val F1 {val_metrics['F1']:.4f} | LR {current_lr:.2e}"
                )

                epoch_record = {
                    "Species": SPECIES,
                    "Branch": branch_name,
                    "Fold": fold,
                    "Epoch": epoch,
                    "TrainLoss": train_loss,
                    "LR": current_lr,
                }
                epoch_record.update({f"Val_{k}": v for k, v in val_metrics.items()})
                epoch_records.append(epoch_record)

                if val_metrics["AUC"] > best_auc:
                    best_auc = val_metrics["AUC"]
                    best_epoch = epoch
                    patience_counter = 0

                    torch.save(
                        {
                            "species": SPECIES,
                            "branch_name": branch_name,
                            "fold": fold,
                            "epoch": epoch,
                            "seed": SEED,
                            "seq_len": dataset.seq_len,
                            "rinalmo_dim": dataset.rinalmo_dim,
                            "physchem_dim": dataset.physchem_dim,
                            "hidden_dim": HIDDEN_DIM,
                            "rinalmo_mid_dim": RINALMO_MID_DIM,
                            "lstm_hidden": LSTM_HIDDEN,
                            "dropout": DROPOUT,
                            "attn_heads": ATTN_HEADS,
                            "branch_repr_dim": BRANCH_REPR_DIM,
                            "model_state_dict": model.state_dict(),
                            "best_val_auc": best_auc,
                        },
                        best_model_path,
                    )
                else:
                    patience_counter += 1

                if patience_counter >= PATIENCE:
                    print(f"[{SPECIES}][{branch_name}][Fold {fold}] Early stopping at epoch {epoch}.")
                    break

            print(f"[{SPECIES}][{branch_name}][Fold {fold}] Best epoch={best_epoch}, Best Val AUC={best_auc:.4f}")

            checkpoint = torch.load(best_model_path, map_location=DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"])

            val_labels, val_probs = predict_branch(model, val_loader)
            oof_probs[branch_name][val_idx] = val_probs.astype(np.float32)

            fold_metrics = compute_metrics(val_labels, val_probs, threshold=THRESHOLD)
            print_metrics(f"{SPECIES} {branch_name} Fold {fold} Best Val", fold_metrics)

            fold_record = {
                "Species": SPECIES,
                "Branch": branch_name,
                "Fold": fold,
                "BestEpoch": best_epoch,
                "BestValAUC": best_auc,
            }
            fold_record.update(fold_metrics)
            fold_records.append(fold_record)

        branch_oof_metrics = compute_metrics(y, oof_probs[branch_name], threshold=THRESHOLD)
        print_metrics(f"{SPECIES} {branch_name} OOF 5-Fold CV", branch_oof_metrics)

    print("\n" + "#" * 100)
    print("Strict meta-level OOF for Logistic Regression meta-classifier")
    print("Important: meta-classifier is NOT evaluated on the same samples used to fit it.")
    print("#" * 100)

    X_meta = build_meta_features(oof_probs)
    feature_names = meta_feature_names()
    print(f"Meta-feature dim: {X_meta.shape[1]} | names: {feature_names}")

    def make_meta_classifier(seed):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=META_C,
                max_iter=3000,
                solver="lbfgs",
                random_state=seed,
            ),
        )

    meta_skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + 2026)
    strict_meta_oof_probs = np.zeros(len(y), dtype=np.float32)
    meta_fold_records = []

    for meta_fold, (meta_train_idx, meta_val_idx) in enumerate(
        meta_skf.split(X_meta, y),
        start=1,
    ):
        meta_clf_fold = make_meta_classifier(SEED + 2026 + meta_fold)
        meta_clf_fold.fit(X_meta[meta_train_idx], y[meta_train_idx])

        val_probs = meta_clf_fold.predict_proba(X_meta[meta_val_idx])[:, 1].astype(np.float32)
        strict_meta_oof_probs[meta_val_idx] = val_probs

        meta_fold_metrics = compute_metrics(y[meta_val_idx], val_probs, threshold=THRESHOLD)
        print_metrics(f"{SPECIES} Stacking MetaFusion Strict Meta-OOF Fold {meta_fold}", meta_fold_metrics)

        record = {
            "Species": SPECIES,
            "MetaFold": meta_fold,
            "TrainN": int(len(meta_train_idx)),
            "ValN": int(len(meta_val_idx)),
        }
        record.update(meta_fold_metrics)
        meta_fold_records.append(record)

    strict_meta_metrics = compute_metrics(y, strict_meta_oof_probs, threshold=THRESHOLD)
    print_metrics(f"{SPECIES} Stacking MetaFusion STRICT OOF 5-Fold CV", strict_meta_metrics)

    final_meta_clf = make_meta_classifier(SEED)
    final_meta_clf.fit(X_meta, y)
    train_fit_meta_probs = final_meta_clf.predict_proba(X_meta)[:, 1].astype(np.float32)
    train_fit_meta_metrics = compute_metrics(y, train_fit_meta_probs, threshold=THRESHOLD)
    print_metrics(f"{SPECIES} Stacking MetaFusion Train-Fit Diagnostic", train_fit_meta_metrics)

    for b in BRANCHES:
        np.save(RESULT_DIR / f"{SPECIES}_{b}_oof_probs.npy", oof_probs[b])

    np.save(RESULT_DIR / f"{SPECIES}_metafusion_strict_oof_probs.npy", strict_meta_oof_probs)
    np.save(RESULT_DIR / f"{SPECIES}_metafusion_train_fit_probs_diagnostic.npy", train_fit_meta_probs)
    np.save(RESULT_DIR / f"{SPECIES}_metafusion_oof_meta_features.npy", X_meta)

    meta_df = pd.DataFrame(X_meta, columns=feature_names)
    meta_df.insert(0, "label", y)
    meta_df.insert(1, "metafusion_strict_oof_prob", strict_meta_oof_probs)
    meta_df.insert(2, "metafusion_train_fit_prob_diagnostic", train_fit_meta_probs)
    meta_df.to_csv(RESULT_DIR / f"{SPECIES}_metafusion_oof_meta_features.csv", index=False)

    pd.DataFrame(fold_records).to_csv(RESULT_DIR / f"{SPECIES}_branch_fold_metrics.csv", index=False)
    pd.DataFrame(epoch_records).to_csv(RESULT_DIR / f"{SPECIES}_branch_epoch_records.csv", index=False)
    pd.DataFrame(meta_fold_records).to_csv(RESULT_DIR / f"{SPECIES}_metafusion_strict_meta_fold_metrics.csv", index=False)

    summary_records = []
    for b in BRANCHES:
        m = compute_metrics(y, oof_probs[b], threshold=THRESHOLD)
        summary_records.append({"Species": SPECIES, "Split": "OOF_5Fold_CV", "Model": f"branch_{b}", **m})
    summary_records.append({"Species": SPECIES, "Split": "Strict_Meta_OOF_5Fold_CV", "Model": "stacking_metafusion_strict", **strict_meta_metrics})
    pd.DataFrame(summary_records).to_csv(RESULT_DIR / f"{SPECIES}_cv_summary.csv", index=False)

    diagnostic_summary = pd.DataFrame([
        {"Species": SPECIES, "Split": "Train_Fit_Diagnostic_Not_For_CV_Report", "Model": "stacking_metafusion_train_fit", **train_fit_meta_metrics}
    ])
    diagnostic_summary.to_csv(RESULT_DIR / f"{SPECIES}_metafusion_train_fit_diagnostic.csv", index=False)

    meta_bundle = {
        "meta_clf": final_meta_clf,
        "species": SPECIES,
        "branches": BRANCHES,
        "feature_names": feature_names,
        "threshold": THRESHOLD,
        "experiment_name": EXPERIMENT_NAME,
        "strict_meta_oof": True,
        "note": "Probability-only strict stacking. Final meta_clf is fitted on all training OOF probabilities for independent-test inference. CV report should use metafusion_strict_oof_probs.",
    }
    with open(MODEL_DIR / f"{SPECIES}_meta_classifier.pkl", "wb") as f:
        pickle.dump(meta_bundle, f)

    print("\n" + "#" * 100)
    print("Strict Stacking MetaFusion training finished.")
    print(f"Strict OOF probs saved to: {RESULT_DIR / f'{SPECIES}_metafusion_strict_oof_probs.npy'}")
    print(f"Meta classifier saved to : {MODEL_DIR / f'{SPECIES}_meta_classifier.pkl'}")
    print(f"Summary saved to         : {RESULT_DIR / f'{SPECIES}_cv_summary.csv'}")
    print(f"Branch models saved to   : {MODEL_DIR}")
    print("#" * 100)


if __name__ == "__main__":
    main()
