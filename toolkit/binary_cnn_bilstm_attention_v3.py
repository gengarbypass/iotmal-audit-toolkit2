#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Binary intrusion detection script: Benign vs Attack.

This script is intentionally generic. It can read:
  1. a directory containing many CICIoT2023 CSV files
  2. one merged CSV file

Labels are converted as:
  Benign -> 0
  all other labels -> 1

Example:
  python binary_cnn_bilstm_attention.py --data_path ./CICIoT2023_official/CSV --out_dir ./outputs_binary
  python binary_cnn_bilstm_attention.py --data_path ./CICIoT2023_official/MERGED_CSV.csv --out_dir ./outputs_binary
"""

import argparse
import glob
import json
import os
import random
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow.keras import Input, Model, layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight


def find_csv_files(data_path):
    """Accept CSV and Parquet inputs (single file or directory)."""
    exts = (".csv", ".parquet")
    if os.path.isfile(data_path):
        if data_path.lower().endswith(exts):
            return [data_path]
        sys.exit(f"[ERROR] data_path is a file but not CSV/Parquet: {data_path}")

    if not os.path.isdir(data_path):
        sys.exit(f"[ERROR] data_path does not exist: {data_path}")

    files = sorted(
        glob.glob(os.path.join(data_path, "**", "*.csv"), recursive=True)
        + glob.glob(os.path.join(data_path, "**", "*.parquet"), recursive=True)
    )
    if not files:
        sys.exit(f"[ERROR] no CSV/Parquet files found under: {data_path}")
    return files


def detect_label_column(df):
    candidates = [
        "MalwareFamily",
        "malwarefamily",
        "malware_family",
        "label",
        "Label",
        "LABEL",
        "class",
        "Class",
        "category",
        "Category",
        "Attack",
        "attack",
    ]
    for c in candidates:
        if c in df.columns:
            return c

    for c in df.columns:
        low = str(c).strip().lower()
        if low in {"label", "class", "category"} or "label" in low:
            return c

    blocked_fallbacks = {"arch", "hash", "__source_file"}
    for c in reversed(df.columns):
        if str(c).strip().lower() not in blocked_fallbacks:
            return c
    return df.columns[-1]


def label_to_binary(value):
    text = str(value).strip().lower()
    if "benign" in text or text in {"normal", "0", "false"}:
        return 0
    return 1


def format_binary_counts(y):
    counts = pd.Series(y).value_counts().sort_index()
    return {
        "Benign": int(counts.get(0, 0)),
        "Attack": int(counts.get(1, 0)),
    }


def print_binary_counts(title, y):
    counts = format_binary_counts(y)
    print(title)
    print(f"  Benign(0): {counts['Benign']}")
    print(f"  Attack(1): {counts['Attack']}")


def downsample_binary(X, y, idx=None, random_state=None):
    if random_state is None:
        random_state = 42
    y_series = pd.Series(y)
    idx0 = y_series[y_series == 0].index
    idx1 = y_series[y_series == 1].index
    n = min(len(idx0), len(idx1))
    if n == 0:
        sys.exit("[ERROR] cannot balance data because one binary class is empty")

    idx0 = idx0.to_series().sample(n=n, random_state=random_state).values
    idx1 = idx1.to_series().sample(n=n, random_state=random_state).values
    keep_idx = np.concatenate([idx0, idx1])
    rng = np.random.default_rng(random_state)
    rng.shuffle(keep_idx)
    if idx is None:
        return X[keep_idx], y[keep_idx]
    return X[keep_idx], y[keep_idx], np.asarray(idx)[keep_idx]


def recall_at_fixed_fpr(y_true, prob_attack, target_fprs=(0.001, 0.0001, 0.00001)):
    fpr, tpr, thresholds = roc_curve(y_true, prob_attack, pos_label=1)
    metrics = {}
    for target in target_fprs:
        valid = np.where(fpr <= target)[0]
        if len(valid) == 0:
            idx = int(np.argmin(fpr))
        else:
            idx = int(valid[np.argmax(tpr[valid])])

        key = f"fpr_{target:g}"
        metrics[key] = {
            "target_fpr": float(target),
            "actual_fpr": float(fpr[idx]),
            "attack_recall": float(tpr[idx]),
            "threshold": float(thresholds[idx]),
        }
    return metrics


def sweep_thresholds(
    y_true,
    prob_attack,
    thresholds=None,
    min_attack_recall=None,
):
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.99, 95)

    rows = []
    for th in thresholds:
        pred = (prob_attack >= th).astype(np.int64)
        acc = accuracy_score(y_true, pred)
        mcc = matthews_corrcoef(y_true, pred)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true,
            pred,
            labels=[0, 1],
            zero_division=0,
        )
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        rows.append(
            {
                "threshold": float(th),
                "accuracy": float(acc),
                "macro_f1": float((f1[0] + f1[1]) / 2),
                "mcc": float(mcc),
                "benign_precision": float(p[0]),
                "benign_recall": float(r[0]),
                "benign_f1": float(f1[0]),
                "attack_precision": float(p[1]),
                "attack_recall": float(r[1]),
                "attack_f1": float(f1[1]),
                "fpr": float(fpr),
                "fnr": float(fnr),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    res = pd.DataFrame(rows)
    if min_attack_recall is not None:
        res = res[res["attack_recall"] >= float(min_attack_recall)].copy()
    return res


def read_one_csv(path, sample_frac, max_rows_per_file, random_state):
    if path.lower().endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    if max_rows_per_file and len(df) > max_rows_per_file:
        df = df.sample(n=max_rows_per_file, random_state=random_state)
    elif sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=random_state)
    return df


def set_global_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_data(
    data_path,
    sample_frac,
    max_rows,
    max_rows_per_file,
    balance_binary,
    random_state,
    feature_names=None,
    strict_feature_match=False,
):
    files = find_csv_files(data_path)
    print(f"[DATA] found {len(files)} CSV file(s)")

    # v3: when max_rows is set without an explicit per-file cap, sample
    # proportionally from EVERY file instead of stopping after the first
    # few files reach max_rows (the old behavior silently ignored later
    # files, biasing the data toward whichever captures sorted first).
    auto_cap = bool(max_rows and not max_rows_per_file and len(files) > 1)
    per_file_cap = max_rows_per_file
    if auto_cap:
        per_file_cap = int(np.ceil(max_rows * 1.2 / len(files)))
        print(
            f"[DATA] max_rows={max_rows} across {len(files)} files -> "
            f"per-file cap {per_file_cap} (proportional sampling from every file)"
        )

    frames = []
    total = 0
    for path in files:
        try:
            df = read_one_csv(path, sample_frac, per_file_cap, random_state)
        except Exception as exc:
            print(f"[WARN] skipped {os.path.basename(path)}: {exc}")
            continue

        df["__source_file"] = os.path.basename(path)
        frames.append(df)
        total += len(df)
        print(f"[DATA] loaded {os.path.basename(path)} rows={len(df)} total={total}")
        if max_rows and total >= max_rows and not auto_cap:
            break

    if not frames:
        sys.exit("[ERROR] all CSV files failed to load")

    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)

    label_col = detect_label_column(df)
    print(f"[DATA] label column: {label_col}")

    y = df[label_col].map(label_to_binary).astype(np.int64)

    # v3: keep row-aligned metadata (original family label, arch, source
    # file) so test predictions can be attributed to malware families.
    meta_cols = {"family_raw": df[label_col].astype(str).str.strip()}
    for extra_col in ["Arch", "arch"]:
        if extra_col in df.columns:
            meta_cols["arch"] = df[extra_col].astype(str)
            break
    for extra_col in ["Hash", "hash"]:
        if extra_col in df.columns:
            meta_cols["hash"] = df[extra_col].astype(str)
            break
    meta_cols["source_file"] = df["__source_file"].astype(str)
    meta = pd.DataFrame(meta_cols)

    drop_cols = [label_col, "__source_file"]
    for extra_col in ["Hash", "hash", "Arch", "arch"]:
        if extra_col in df.columns and extra_col not in drop_cols:
            drop_cols.append(extra_col)
    X = df.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if feature_names is not None:
        missing_cols = [c for c in feature_names if c not in X.columns]
        extra_cols = [c for c in X.columns if c not in feature_names]
        if strict_feature_match and (missing_cols or extra_cols):
            msg = [
                "[ERROR] external feature alignment failed.",
                f"  required_features={len(feature_names)}",
                f"  missing_in_external={len(missing_cols)}",
                f"  extra_in_external={len(extra_cols)}",
            ]
            if missing_cols:
                msg.append(f"  missing_examples={missing_cols[:20]}")
            if extra_cols:
                msg.append(f"  extra_examples={extra_cols[:20]}")
            sys.exit("\n".join(msg))
        for c in missing_cols:
            X[c] = 0.0
        X = X.loc[:, feature_names]
        print(f"[DATA] aligned external features: matched={len(feature_names) - len(missing_cols)} "
              f"missing_filled={len(missing_cols)} extra_dropped={len(extra_cols)}")

    if feature_names is None:
        nunique = X.nunique(dropna=False)
        const_cols = nunique[nunique <= 1].index.tolist()
        if const_cols:
            X = X.drop(columns=const_cols)
            print(f"[DATA] removed constant columns: {len(const_cols)}")

    if X.shape[1] == 0:
        sys.exit("[ERROR] no numeric feature columns remain after preprocessing")

    print_binary_counts("[DATA] binary label distribution before balance:", y)

    if y.nunique() < 2:
        sys.exit("[ERROR] binary labels contain only one class; check label column/data")

    if balance_binary:
        X_values, y_values, keep_idx = downsample_binary(
            X.astype(np.float32).values, y.values, np.arange(len(y))
        )
        X = pd.DataFrame(X_values, columns=X.columns)
        y = pd.Series(y_values)
        meta = meta.iloc[keep_idx].reset_index(drop=True)
        print_binary_counts("[DATA] binary label distribution after full-data balance:", y)

    meta = meta.reset_index(drop=True)
    return X.astype(np.float32).values, y.values, X.columns.tolist(), label_col, meta


def _row_keys(X):
    """View each feature row as one hashable record for exact-duplicate grouping."""
    Xc = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    return Xc.view([("", Xc.dtype)] * Xc.shape[1]).reshape(-1)


def collision_audit(X, y, meta, feature_names, out_dir, max_report_rows=50):
    """Quantify label conflicts among identical feature vectors.

    Rows whose exact feature vector appears with BOTH labels are ambiguous for
    ANY model trained on these features; the sum of minority counts inside
    those groups is a lower bound on the achievable error (Bayes floor).

    Returns (row_conflict_flags, conflict_keys, summary_dict).
    """
    keys = _row_keys(X)
    uniq_keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    attack_per_group = np.bincount(inverse, weights=np.asarray(y, dtype=np.float64)).astype(np.int64)
    benign_per_group = counts - attack_per_group
    mixed = (attack_per_group > 0) & (benign_per_group > 0)
    minority = np.minimum(attack_per_group, benign_per_group)
    bayes_lb = int(minority[mixed].sum())
    row_flags = mixed[inverse]
    n_rows = len(y)

    summary = {
        "n_rows": int(n_rows),
        "n_unique_feature_vectors": int(len(counts)),
        "n_conflicting_vectors": int(mixed.sum()),
        "n_rows_on_conflicting_vectors": int(row_flags.sum()),
        "irreducible_error_lower_bound_rows": bayes_lb,
        "irreducible_error_lower_bound_rate": float(bayes_lb / max(n_rows, 1)),
    }
    print("[COLLISION AUDIT]")
    print(f"  unique feature vectors: {summary['n_unique_feature_vectors']} / {n_rows} rows")
    print(f"  vectors carrying BOTH labels: {summary['n_conflicting_vectors']}")
    print(
        f"  rows sitting on conflicting vectors: {summary['n_rows_on_conflicting_vectors']} "
        f"({100.0 * summary['n_rows_on_conflicting_vectors'] / max(n_rows, 1):.2f}%)"
    )
    print(
        f"  irreducible-error lower bound given these features: {bayes_lb} rows "
        f"({100.0 * summary['irreducible_error_lower_bound_rate']:.2f}%)"
    )

    # Detail the worst conflicting patterns with family attribution.
    try:
        order_rows = np.argsort(inverse, kind="stable")
        group_starts = np.searchsorted(inverse[order_rows], np.arange(len(counts)))
        score = np.where(mixed, minority, -1)
        top_groups = np.argsort(-score)[:max_report_rows]
        records = []
        fam = meta["family_raw"].values if meta is not None and "family_raw" in meta else None
        for g in top_groups:
            if not mixed[g]:
                break
            members = order_rows[group_starts[g]: group_starts[g] + counts[g]]
            rec = {
                "n_rows": int(counts[g]),
                "n_benign": int(benign_per_group[g]),
                "n_attack": int(attack_per_group[g]),
                "min_side": int(minority[g]),
            }
            if fam is not None:
                fam_counts = pd.Series(fam[members]).value_counts()
                rec["families"] = "; ".join(
                    f"{name}:{cnt}" for name, cnt in fam_counts.head(5).items()
                )
            example = np.asarray(X)[members[0]]
            for fname, val in zip(feature_names, example):
                rec[fname] = float(val)
            records.append(rec)
        if records:
            pd.DataFrame(records).to_csv(
                os.path.join(out_dir, "feature_collision_report.csv"), index=False
            )
            print(
                f"  top {len(records)} conflicting patterns written to "
                "feature_collision_report.csv"
            )
    except Exception as exc:
        print(f"[WARN] collision detail export skipped: {exc}")

    conflict_keys = uniq_keys[mixed]
    return row_flags, conflict_keys, summary


def flag_rows_in_keys(X, conflict_keys):
    """Mark rows of X whose feature vector matches a known conflicting pattern."""
    if conflict_keys is None or len(conflict_keys) == 0:
        return np.zeros(len(X), dtype=bool)
    return np.isin(_row_keys(X), conflict_keys)


def attention_step_spans(n_features, n_blocks):
    """Map post-pooling attention steps back to approximate input feature ranges.

    Each conv block is Conv1D(kernel=3, stride=1, same) + MaxPooling1D(2, same),
    so every attention step aggregates a window of adjacent input features
    rather than a single named feature.
    """
    rf, jump = 1, 1
    for _ in range(n_blocks):
        rf += (3 - 1) * jump  # Conv1D kernel 3
        rf += (2 - 1) * jump  # MaxPooling1D pool 2
        jump *= 2
    n_steps = n_features
    for _ in range(n_blocks):
        n_steps = int(np.ceil(n_steps / 2))
    spans = []
    for k in range(n_steps):
        center = k * jump
        lo = max(0, center - rf // 2)
        hi = min(n_features - 1, center + rf // 2)
        spans.append((lo, hi))
    return spans


def permutation_importance(model, X2d, y_true, feature_names, sample_n, seed, batch_size=1024):
    """Model-agnostic feature importance: ROC-AUC drop when one feature is shuffled."""
    rng = np.random.default_rng(seed)
    n = min(int(sample_n), len(X2d))
    take = rng.choice(len(X2d), size=n, replace=False)
    Xs = np.array(X2d[take], dtype=np.float32)
    ys = np.asarray(y_true)[take]
    if len(np.unique(ys)) < 2:
        print("[WARN] permutation importance skipped: subsample has one class")
        return None
    base_prob = model.predict(Xs[..., np.newaxis], batch_size=batch_size, verbose=0).reshape(-1)
    base_auc = roc_auc_score(ys, base_prob)
    rows = []
    for j, fname in enumerate(feature_names):
        Xp = Xs.copy()
        Xp[:, j] = Xp[rng.permutation(n), j]
        prob = model.predict(Xp[..., np.newaxis], batch_size=batch_size, verbose=0).reshape(-1)
        rows.append({
            "feature": fname,
            "auc_drop": float(base_auc - roc_auc_score(ys, prob)),
        })
    df = pd.DataFrame(rows).sort_values("auc_drop", ascending=False).reset_index(drop=True)
    df["base_auc"] = base_auc
    return df


class AttentionLayer(layers.Layer):
    def build(self, input_shape):
        feat = int(input_shape[-1])
        self.W = self.add_weight(
            name="att_W",
            shape=(feat, feat),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="att_b",
            shape=(feat,),
            initializer="zeros",
            trainable=True,
        )
        self.u = self.add_weight(
            name="att_u",
            shape=(feat, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        uit = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        score = tf.squeeze(tf.tensordot(uit, self.u, axes=1), -1)
        alpha = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(x * tf.expand_dims(alpha, -1), axis=1)
        return context, alpha


def build_model(input_len, conv_filters, lstm_units, dense_units, dropout, lr):
    inp = Input(shape=(input_len, 1), name="input")
    x = inp
    for f in conv_filters:
        x = layers.Conv1D(f, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2, padding="same")(x)

    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True))(x)
    x, attn = AttentionLayer()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid", name="binary_output")(x)

    model = Model(inp, out, name="cnn_bilstm_attention_binary")
    model.compile(
        optimizer=Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    attn_model = Model(inp, attn, name="attention_weights")
    return model, attn_model


def binary_focal_loss(alpha=0.25, gamma=2.0):
    alpha = float(alpha)
    gamma = float(gamma)

    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        alpha_factor = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        focal_weight = tf.pow(1.0 - pt, gamma)
        bce = -tf.math.log(pt)
        return tf.reduce_mean(alpha_factor * focal_weight * bce)

    return loss_fn


def save_confusion_matrix(cm, out_dir):
    pd.DataFrame(
        cm,
        index=["true_benign", "true_attack"],
        columns=["pred_benign", "pred_attack"],
    ).to_csv(os.path.join(out_dir, "confusion_matrix.csv"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Benign", "Attack"])
        ax.set_yticklabels(["Benign", "Attack"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"[WARN] confusion_matrix.png skipped: {exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", help="CSV file or directory containing CSV files")
    parser.add_argument("--train_data_path", help="Training CSV file or directory for external-test experiments")
    parser.add_argument("--external_test_data_path", help="External test CSV file or directory")
    parser.add_argument("--out_dir", default="./outputs_binary")
    parser.add_argument("--sample_frac", type=float, default=1.0)
    parser.add_argument("--max_rows", type=int, default=400000)
    parser.add_argument("--max_rows_per_file", type=int, default=0)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument(
        "--allow_feature_fill",
        action="store_true",
        help="Allow missing external features to be filled with 0. Disabled by default for external tests.",
    )
    parser.add_argument("--balance_binary", action="store_true", help="Downsample Attack to match Benign count")
    parser.add_argument(
        "--balance_train_only",
        action="store_true",
        help="Downsample only the training split; validation/test keep the original class ratio",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for Attack probability")
    parser.add_argument(
        "--threshold_mode",
        choices=["fixed", "val_macro_f1", "val_attack_recall"],
        default="fixed",
        help="Choose threshold on validation data or keep the fixed threshold",
    )
    parser.add_argument(
        "--threshold_grid",
        default="0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15,0.16,0.17,0.18,0.19,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95",
        help="Comma-separated threshold candidates for validation tuning",
    )
    parser.add_argument(
        "--threshold_min_attack_recall",
        type=float,
        default=0.95,
        help="Minimum validation attack recall when threshold_mode=val_attack_recall",
    )
    parser.add_argument(
        "--val_size",
        type=float,
        default=0.1,
        help="Fraction of the training pool reserved for validation threshold tuning",
    )
    parser.add_argument(
        "--class_weight_mode",
        choices=["balanced", "none"],
        default="balanced",
        help="Use balanced class weights or disable class weights",
    )
    parser.add_argument(
        "--loss_mode",
        choices=["bce", "focal"],
        default="bce",
        help="Training loss function",
    )
    parser.add_argument("--focal_alpha", type=float, default=0.25, help="Alpha for focal loss")
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="Gamma for focal loss")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--conv_filters", default="32,64")
    parser.add_argument("--lstm_units", type=int, default=64)
    parser.add_argument("--dense_units", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--no_collision_audit",
        action="store_true",
        help="Skip the identical-feature-vector label-conflict audit",
    )
    parser.add_argument(
        "--perm_importance_n",
        type=int,
        default=20000,
        help="Test rows sampled for permutation feature importance (0 disables)",
    )
    parser.add_argument(
        "--split_by_hash",
        action="store_true",
        help="Group the train/test split by sample Hash so no binary's windows "
             "leak across the split; also enables sample-level aggregated metrics",
    )
    parser.add_argument(
        "--exclude_families",
        default="",
        help="Comma-separated family labels to drop from the primary data "
             "before any split (e.g. 'Unknown'); case-insensitive",
    )
    args = parser.parse_args()

    set_global_seed(args.seed)

    if not args.data_path and not args.train_data_path:
        sys.exit("[ERROR] provide --data_path or --train_data_path")
    if args.external_test_data_path and not args.train_data_path:
        sys.exit("[ERROR] --external_test_data_path requires --train_data_path")
    if args.balance_binary and args.balance_train_only:
        sys.exit("[ERROR] use only one of --balance_binary or --balance_train_only")
    if args.threshold_mode != "fixed" and not (0.0 < args.val_size < 1.0):
        sys.exit("[ERROR] --val_size must be in (0, 1) when threshold tuning is enabled")

    os.makedirs(args.out_dir, exist_ok=True)
    conv_filters = [int(x) for x in args.conv_filters.split(",") if x.strip()]

    start = time.time()
    data_path = args.train_data_path or args.data_path
    X, y, feature_names, label_col, meta = load_data(
        data_path,
        args.sample_frac,
        args.max_rows,
        args.max_rows_per_file,
        args.balance_binary,
        args.seed,
    )

    collision_summary = None
    conflict_keys = None
    if args.exclude_families.strip():
        excl = {s.strip().lower() for s in args.exclude_families.split(",") if s.strip()}
        keep = ~meta["family_raw"].str.strip().str.lower().isin(excl)
        n_drop = int((~keep).sum())
        X = X[keep.values]
        y = y[keep.values]
        meta = meta[keep.values].reset_index(drop=True)
        print(f"[DATA] excluded families {sorted(excl)}: dropped {n_drop} rows, {len(y)} remain")
        print_binary_counts("[DATA] binary distribution after exclusion:", y)
        if len(np.unique(y)) < 2:
            sys.exit("[ERROR] exclusion removed an entire class")
    if not args.no_collision_audit:
        _, conflict_keys, collision_summary = collision_audit(
            X, y, meta, feature_names, args.out_dir
        )

    external_label_col = None
    external_feature_names = None
    if args.external_test_data_path:
        print(f"[EXTERNAL TEST] loading external test data: {args.external_test_data_path}")
        X_train, y_train = X, y
        idx_train = None
        X_test, y_test, external_feature_names, external_label_col, meta_test = load_data(
            args.external_test_data_path,
            args.sample_frac,
            args.max_rows,
            args.max_rows_per_file,
            False,
            args.seed,
            feature_names=feature_names,
            strict_feature_match=not args.allow_feature_fill,
        )
    else:
        idx_all = np.arange(len(y))
        if args.split_by_hash:
            if "hash" not in meta.columns:
                sys.exit("[ERROR] --split_by_hash requires a Hash column in the data")
            from sklearn.model_selection import GroupShuffleSplit

            gss = GroupShuffleSplit(
                n_splits=1, test_size=args.test_size, random_state=args.seed
            )
            idx_train, idx_test = next(gss.split(X, y, groups=meta["hash"].values))
            X_train, X_test = X[idx_train], X[idx_test]
            y_train, y_test = y[idx_train], y[idx_test]
            print(
                f"[SPLIT] group split by Hash: "
                f"{meta['hash'].iloc[idx_train].nunique()} train samples / "
                f"{meta['hash'].iloc[idx_test].nunique()} test samples (zero overlap)"
            )
        else:
            X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
                X,
                y,
                idx_all,
                test_size=args.test_size,
                random_state=args.seed,
                stratify=y,
            )
        meta_test = meta.iloc[idx_test].reset_index(drop=True)

    test_conflict_flags = flag_rows_in_keys(X_test, conflict_keys)

    train_distribution_before_balance = format_binary_counts(y_train)
    test_distribution = format_binary_counts(y_test)
    print_binary_counts("[SPLIT] train distribution before train-only balance:", y_train)
    print_binary_counts("[SPLIT] test distribution:", y_test)

    if args.balance_train_only:
        if idx_train is not None:
            X_train, y_train, idx_train = downsample_binary(X_train, y_train, idx_train)
        else:
            X_train, y_train = downsample_binary(X_train, y_train)
        print_binary_counts("[SPLIT] train distribution after train-only balance:", y_train)

    train_distribution_after_balance = format_binary_counts(y_train)
    threshold_tuning_df = None
    selected_threshold = float(args.threshold)
    val_distribution = None

    if args.threshold_mode != "fixed":
        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=args.val_size,
            random_state=args.seed,
            stratify=y_train,
        )
        val_distribution = format_binary_counts(y_val)
        print_binary_counts("[SPLIT] validation distribution for threshold tuning:", y_val)
    else:
        X_val = None
        y_val = None

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)[..., np.newaxis]
    X_test_2d = scaler.transform(X_test).astype(np.float32)
    X_test = X_test_2d[..., np.newaxis]
    if X_val is not None:
        X_val = scaler.transform(X_val).astype(np.float32)[..., np.newaxis]

    if args.class_weight_mode == "balanced":
        classes = np.unique(y_train)
        weights = compute_class_weight("balanced", classes=classes, y=y_train)
        class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    else:
        class_weight = None
    print(f"[TRAIN] class_weight: {class_weight}")

    if args.loss_mode == "focal":
        loss_fn = binary_focal_loss(alpha=args.focal_alpha, gamma=args.focal_gamma)
    else:
        loss_fn = "binary_crossentropy"
    print(f"[TRAIN] loss_mode: {args.loss_mode}")

    model, attn_model = build_model(
        X_train.shape[1],
        conv_filters,
        args.lstm_units,
        args.dense_units,
        args.dropout,
        args.lr,
    )
    model.compile(
        optimizer=Adam(args.lr),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]

    fit_kwargs = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    if X_val is not None:
        fit_kwargs["validation_data"] = (X_val, y_val)
    else:
        fit_kwargs["validation_split"] = 0.1
    history = model.fit(X_train, y_train, **fit_kwargs)

    if args.threshold_mode != "fixed":
        val_prob = model.predict(X_val, batch_size=1024, verbose=0).reshape(-1)
        threshold_candidates = [float(x) for x in args.threshold_grid.split(",") if x.strip()]
        threshold_tuning_df = sweep_thresholds(
            y_val,
            val_prob,
            thresholds=threshold_candidates,
            min_attack_recall=(
                args.threshold_min_attack_recall if args.threshold_mode == "val_attack_recall" else None
            ),
        )
        if threshold_tuning_df.empty:
            sys.exit(
                "[ERROR] no threshold satisfied the tuning constraint; "
                "relax --threshold_min_attack_recall or switch to --threshold_mode val_macro_f1"
            )
        if args.threshold_mode == "val_attack_recall":
            best_row = threshold_tuning_df.sort_values(
                ["benign_precision", "macro_f1", "mcc", "threshold"],
                ascending=[False, False, False, True],
            ).iloc[0]
        else:
            best_row = threshold_tuning_df.sort_values(
                ["macro_f1", "mcc", "benign_precision", "attack_recall", "threshold"],
                ascending=[False, False, False, False, True],
            ).iloc[0]
        selected_threshold = float(best_row["threshold"])
        print("[THRESHOLD TUNING]")
        print(
            f"mode={args.threshold_mode} selected_threshold={selected_threshold:.6f} "
            f"val_macro_f1={float(best_row['macro_f1']):.6f} "
            f"val_benign_precision={float(best_row['benign_precision']):.6f} "
            f"val_attack_recall={float(best_row['attack_recall']):.6f}"
        )

    prob = model.predict(X_test, batch_size=1024, verbose=0).reshape(-1)
    prob_std = float(np.std(prob))
    prob_min = float(np.min(prob))
    prob_max = float(np.max(prob))
    prediction_warning = None
    if prob_std < 1e-6 or (prob_max - prob_min) < 1e-6:
        prediction_warning = (
            "Predicted probabilities are nearly constant; this external-test result is invalid "
            "for claiming generalization. Check feature alignment/domain shift."
        )
        print(f"[WARN] {prediction_warning}")
    pred = (prob >= selected_threshold).astype(np.int64)

    acc = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, zero_division=0)
    recall = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, pred, average="weighted", zero_division=0)
    pr_auc_attack = average_precision_score(y_test, prob)
    pr_auc_benign = average_precision_score(1 - y_test, 1.0 - prob)
    roc_auc = roc_auc_score(y_test, prob)
    mcc = matthews_corrcoef(y_test, pred)
    fixed_fpr_metrics = recall_at_fixed_fpr(y_test, prob)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    report = classification_report(
        y_test,
        pred,
        target_names=["Benign", "Attack"],
        digits=4,
        zero_division=0,
    )

    print("[RESULT]")
    print(f"Accuracy:    {acc:.6f}")
    print(f"Precision:   {precision:.6f}")
    print(f"Recall:      {recall:.6f}")
    print(f"F1(Attack):  {f1:.6f}")
    print(f"Macro-F1:    {macro_f1:.6f}")
    print(f"PR-AUC(Attack): {pr_auc_attack:.6f}")
    print(f"PR-AUC(Benign): {pr_auc_benign:.6f}")
    print(f"ROC-AUC:     {roc_auc:.6f}")
    print(f"MCC:         {mcc:.6f}")
    print(f"Threshold:   {selected_threshold:.6f}")
    print(f"Prob range:  min={prob_min:.6f} max={prob_max:.6f} std={prob_std:.6f}")
    print("[FIXED FPR]")
    for item in fixed_fpr_metrics.values():
        print(
            "target_fpr={target_fpr:.6g} actual_fpr={actual_fpr:.6g} "
            "attack_recall={attack_recall:.6f} threshold={threshold:.6f}".format(**item)
        )
    print(report)

    with open(os.path.join(args.out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.out_dir, "extra_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.6f}\n")
        f.write(f"Macro-F1: {macro_f1:.6f}\n")
        f.write(f"Weighted-F1: {weighted_f1:.6f}\n")
        f.write(f"PR-AUC(Attack): {pr_auc_attack:.6f}\n")
        f.write(f"PR-AUC(Benign): {pr_auc_benign:.6f}\n")
        f.write(f"ROC-AUC: {roc_auc:.6f}\n")
        f.write(f"MCC: {mcc:.6f}\n")
        f.write(f"Threshold: {selected_threshold:.6f}\n")
        f.write(f"Prob min: {prob_min:.8f}\n")
        f.write(f"Prob max: {prob_max:.8f}\n")
        f.write(f"Prob std: {prob_std:.8f}\n")
        if prediction_warning:
            f.write(f"WARNING: {prediction_warning}\n")
        f.write("\nFixed FPR attack recall:\n")
        for key, item in fixed_fpr_metrics.items():
            f.write(
                f"{key}: target_fpr={item['target_fpr']:.8f}, "
                f"actual_fpr={item['actual_fpr']:.8f}, "
                f"attack_recall={item['attack_recall']:.6f}, "
                f"threshold={item['threshold']:.8f}\n"
            )
    save_confusion_matrix(cm, args.out_dir)
    pred_df = pd.DataFrame(
        {
            "y_true": y_test.astype(int),
            "prob_attack": prob.astype(float),
            "y_pred": pred.astype(int),
        }
    )
    if meta_test is not None and len(meta_test) == len(pred_df):
        pred_df["family"] = meta_test["family_raw"].values
        if "arch" in meta_test.columns:
            pred_df["arch"] = meta_test["arch"].values
        if "hash" in meta_test.columns:
            pred_df["hash"] = meta_test["hash"].values
        pred_df["source_file"] = meta_test["source_file"].values
    if test_conflict_flags is not None and len(test_conflict_flags) == len(pred_df):
        pred_df["conflict_pattern"] = test_conflict_flags.astype(int)
    pred_df.to_csv(os.path.join(args.out_dir, "predictions.csv"), index=False)

    # v3: sample-level (per-Hash) aggregated evaluation. A binary is judged by
    # ALL of its traffic windows, which is the deployment-relevant unit and
    # neutralises individually-ambiguous windows.
    sample_level_metrics = None
    if "hash" in pred_df.columns:
        agg = pred_df.groupby("hash").agg(
            y=("y_true", "max"),
            family=("family", "first"),
            n_windows=("y_true", "size"),
            prob_mean=("prob_attack", "mean"),
            attack_window_frac=("prob_attack", lambda s: float((s >= selected_threshold).mean())),
        )
        agg["pred_prob_mean"] = (agg["prob_mean"] >= selected_threshold).astype(int)
        agg["pred_frac_030"] = (agg["attack_window_frac"] >= 0.3).astype(int)
        agg.reset_index().to_csv(
            os.path.join(args.out_dir, "sample_predictions.csv"), index=False
        )
        sample_level_metrics = {}
        for rule, col in [("prob_mean", "pred_prob_mean"), ("frac_0.3", "pred_frac_030")]:
            sp = agg[col].values
            sy = agg["y"].values
            sample_level_metrics[rule] = {
                "n_samples": int(len(agg)),
                "accuracy": float(accuracy_score(sy, sp)),
                "macro_f1": float(f1_score(sy, sp, average="macro", zero_division=0)),
                "attack_recall": float(recall_score(sy, sp, zero_division=0)),
                "benign_recall": float(recall_score(1 - sy, 1 - sp, zero_division=0)),
            }
        print("[SAMPLE LEVEL]", json.dumps(sample_level_metrics, indent=1))

    # v3: per-family detection report — shows exactly which families the
    # false negatives concentrate in.
    if "family" in pred_df.columns:
        grp = pred_df.groupby("family", dropna=False)
        fam_df = pd.DataFrame(
            {
                "n_test": grp.size(),
                "label_attack_share": grp["y_true"].mean(),
                "pred_attack_share": grp["y_pred"].mean(),
                "mean_prob_attack": grp["prob_attack"].mean(),
            }
        )
        if "conflict_pattern" in pred_df.columns:
            fam_df["conflict_share"] = grp["conflict_pattern"].mean()
        fam_df["correct_rate"] = np.where(
            fam_df["label_attack_share"] >= 0.5,
            fam_df["pred_attack_share"],
            1.0 - fam_df["pred_attack_share"],
        )
        fam_df = fam_df.sort_values("correct_rate").reset_index()
        fam_df.to_csv(os.path.join(args.out_dir, "per_family_recall.csv"), index=False)
        print("[PER-FAMILY] lowest detection rates:")
        print(fam_df.head(10).to_string(index=False))

    if threshold_tuning_df is not None:
        threshold_tuning_df.to_csv(os.path.join(args.out_dir, "threshold_tuning.csv"), index=False)

    model.save(os.path.join(args.out_dir, "model.keras"))

    # Save average attention weights for a small test subset.
    # v3: attention operates on the pooled TIME STEPS (n_features / 2^blocks),
    # not on individual input features. Label each step with the input feature
    # range its receptive field covers instead of borrowing the first N
    # feature names (which was misleading).
    try:
        sample_n = min(512, len(X_test))
        attn = attn_model.predict(X_test[:sample_n], verbose=0)
        avg_attn = attn.mean(axis=0)
        spans = attention_step_spans(len(feature_names), n_blocks=len(conv_filters))
        rows = []
        for k, w in enumerate(avg_attn):
            lo, hi = spans[k] if k < len(spans) else (None, None)
            covered = (
                "|".join(feature_names[lo: hi + 1]) if lo is not None else ""
            )
            rows.append(
                {
                    "step": f"step_{k}",
                    "attention": float(w),
                    "approx_feature_index_range": f"{lo}-{hi}" if lo is not None else "",
                    "covered_features_approx": covered,
                }
            )
        pd.DataFrame(rows).sort_values("attention", ascending=False).to_csv(
            os.path.join(args.out_dir, "attention_weights.csv"),
            index=False,
        )
    except Exception as exc:
        print(f"[WARN] attention export skipped: {exc}")

    # v3: permutation importance gives per-FEATURE attribution that the
    # step-level attention cannot provide.
    perm_df = None
    if args.perm_importance_n and args.perm_importance_n > 0:
        try:
            perm_df = permutation_importance(
                model,
                X_test_2d,
                y_test,
                feature_names,
                sample_n=args.perm_importance_n,
                seed=args.seed,
            )
            if perm_df is not None:
                perm_df.to_csv(
                    os.path.join(args.out_dir, "permutation_importance.csv"), index=False
                )
                print("[PERM IMPORTANCE] top features by ROC-AUC drop:")
                print(perm_df.head(10).to_string(index=False))
        except Exception as exc:
            print(f"[WARN] permutation importance skipped: {exc}")

    results = {
        "task": "binary Benign vs Attack",
        "data_path": args.data_path,
        "train_data_path": data_path,
        "external_test_data_path": args.external_test_data_path,
        "label_column": label_col,
        "external_label_column": external_label_col,
        "n_samples": int(len(y)),
        "n_train_samples": int(len(y_train)),
        "n_test_samples": int(len(y_test)),
        "n_features": int(len(feature_names)),
        "external_n_features_after_alignment": int(len(external_feature_names or feature_names)),
        "label_distribution": {
            "Benign": int((y == 0).sum()),
            "Attack": int((y == 1).sum()),
        },
        "train_distribution_before_balance": train_distribution_before_balance,
        "train_distribution_after_balance": train_distribution_after_balance,
        "validation_distribution": val_distribution,
        "test_distribution": test_distribution,
        "accuracy": float(acc),
        "precision_attack": float(precision),
        "recall_attack": float(recall),
        "f1_attack": float(f1),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "pr_auc_attack": float(pr_auc_attack),
        "pr_auc_benign": float(pr_auc_benign),
        "roc_auc": float(roc_auc),
        "mcc": float(mcc),
        "prob_min": prob_min,
        "prob_max": prob_max,
        "prob_std": prob_std,
        "prediction_warning": prediction_warning,
        "fixed_fpr_attack_recall": fixed_fpr_metrics,
        "threshold": float(selected_threshold),
        "threshold_mode": args.threshold_mode,
        "class_weight_mode": args.class_weight_mode,
        "loss_mode": args.loss_mode,
        "focal_alpha": float(args.focal_alpha),
        "focal_gamma": float(args.focal_gamma),
        "confusion_matrix": cm.tolist(),
        "collision_audit": collision_summary,
        "sample_level_metrics": sample_level_metrics,
        "test_rows_on_conflicting_vectors": (
            int(test_conflict_flags.sum()) if test_conflict_flags is not None else None
        ),
        "model_params": int(model.count_params()),
        "elapsed_seconds": float(time.time() - start),
        "args": vars(args),
        "history": {k: [float(x) for x in v] for k, v in history.history.items()},
    }
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[DONE] outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
