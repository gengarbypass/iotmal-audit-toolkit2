#!/usr/bin/env python3
"""Quantify Benign/Attack feature overlap and test whether feature-subset
training can help.

Outputs (in --out_dir):
  per_feature_discrimination.csv
      For every feature: histogram overlap coefficient (1.0 = the two classes
      have identical distributions on this feature), Jensen-Shannon divergence,
      KS statistic, and single-feature ROC-AUC.
  collision_vs_feature_subset.csv
      For the full feature set and top-k discriminative subsets: how many rows
      sit on feature vectors that carry BOTH labels, and the resulting
      irreducible-error lower bound. Demonstrates empirically that REMOVING
      features can only merge more benign/attack rows, never separate them.

Usage:
  python feature_overlap_analysis.py --data_path <csv_dir> --max_rows 800000
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------- data loading
def find_csv_files(data_path):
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
        "MalwareFamily", "malwarefamily", "malware_family",
        "label", "Label", "LABEL", "class", "Class",
        "category", "Category", "Attack", "attack",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if "label" in str(c).strip().lower():
            return c
    return df.columns[-1]


def label_to_binary(value):
    text = str(value).strip().lower()
    if "benign" in text or text in {"normal", "0", "false"}:
        return 0
    return 1


def load_data(data_path, max_rows, seed):
    files = find_csv_files(data_path)
    print(f"[DATA] found {len(files)} CSV file(s)")
    cap = None
    if max_rows and len(files) > 1:
        cap = int(np.ceil(max_rows * 1.2 / len(files)))
        print(f"[DATA] per-file cap {cap} (proportional sampling from every file)")
    frames = []
    for path in files:
        if path.lower().endswith(".parquet"):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        if cap and len(df) > cap:
            df = df.sample(n=cap, random_state=seed)
        frames.append(df)
        print(f"[DATA] loaded {os.path.basename(path)} rows={len(df)}")
    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    label_col = detect_label_column(df)
    print(f"[DATA] label column: {label_col}")
    y = df[label_col].map(label_to_binary).astype(np.int64).values
    drop_cols = [label_col] + [c for c in ["Hash", "hash", "Arch", "arch"] if c in df.columns]
    X = df.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    nunique = X.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        X = X.drop(columns=const_cols)
        print(f"[DATA] removed constant columns: {len(const_cols)}")
    return X.astype(np.float32), y


# ------------------------------------------------------ per-feature statistics
def hist_overlap_and_js(a, b, bins=64):
    """Overlap coefficient (sum of min of normalized histograms) and JS divergence."""
    lo = float(min(np.quantile(a, 0.001), np.quantile(b, 0.001)))
    hi = float(max(np.quantile(a, 0.999), np.quantile(b, 0.999)))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo = float(min(a.min(), b.min()))
        hi = float(max(a.max(), b.max()))
        if lo == hi:  # constant feature
            return 1.0, 0.0
    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(np.clip(a, lo, hi), bins=edges)
    pb, _ = np.histogram(np.clip(b, lo, hi), bins=edges)
    pa = pa / max(pa.sum(), 1)
    pb = pb / max(pb.sum(), 1)
    overlap = float(np.minimum(pa, pb).sum())

    m = 0.5 * (pa + pb)

    def kl(p, q):
        mask = p > 0
        return float(np.sum(p[mask] * np.log2(p[mask] / np.maximum(q[mask], 1e-12))))

    js = 0.5 * kl(pa, m) + 0.5 * kl(pb, m)
    return overlap, js


def per_feature_table(X, y, seed, stat_rows=200000, ks_rows=50000):
    rng = np.random.default_rng(seed)
    n = len(y)
    take = rng.choice(n, size=min(stat_rows, n), replace=False)
    Xs, ys = X.values[take], y[take]
    ben, atk = Xs[ys == 0], Xs[ys == 1]
    ks_b = ben[rng.choice(len(ben), size=min(ks_rows, len(ben)), replace=False)]
    ks_a = atk[rng.choice(len(atk), size=min(ks_rows, len(atk)), replace=False)]

    rows = []
    for j, name in enumerate(X.columns):
        overlap, js = hist_overlap_and_js(ben[:, j], atk[:, j])
        ks = float(ks_2samp(ks_b[:, j], ks_a[:, j]).statistic)
        try:
            auc = roc_auc_score(ys, Xs[:, j])
            auc = float(max(auc, 1.0 - auc))
        except ValueError:
            auc = 0.5
        rows.append({
            "feature": name,
            "hist_overlap": overlap,       # 1.0 => 该特征上两类分布完全一致
            "js_divergence_bits": js,      # 0   => 完全一致
            "ks_statistic": ks,
            "single_feature_auc": auc,     # 0.5 => 单特征无判别力
        })
    df = pd.DataFrame(rows).sort_values("single_feature_auc", ascending=False)
    return df.reset_index(drop=True)


# ------------------------------------------------- collisions vs feature subset
def collision_stats(X_values, y):
    Xc = np.ascontiguousarray(np.asarray(X_values, dtype=np.float32))
    keys = Xc.view([("", Xc.dtype)] * Xc.shape[1]).reshape(-1)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    attack = np.bincount(inverse, weights=y.astype(np.float64)).astype(np.int64)
    benign = counts - attack
    mixed = (attack > 0) & (benign > 0)
    minority = np.minimum(attack, benign)
    return {
        "n_unique_vectors": int(len(counts)),
        "n_conflicting_vectors": int(mixed.sum()),
        "rows_on_conflicting_vectors": int(mixed[inverse].sum()),
        "bayes_error_lower_bound_rows": int(minority[mixed].sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--out_dir", default="./overlap_analysis")
    ap.add_argument("--max_rows", type=int, default=800000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--subset_sizes", default="",
        help="Comma-separated top-k sizes to test, e.g. '30,25,20,15,10,5'. "
             "Default: auto from feature count.",
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    X, y = load_data(args.data_path, args.max_rows, args.seed)
    n_ben, n_atk = int((y == 0).sum()), int((y == 1).sum())
    print(f"[DATA] rows={len(y)}  Benign={n_ben}  Attack={n_atk}  features={X.shape[1]}")

    # 1) 每个特征的类间重合程度与判别力
    feat_df = per_feature_table(X, y, args.seed)
    feat_path = os.path.join(args.out_dir, "per_feature_discrimination.csv")
    feat_df.to_csv(feat_path, index=False)
    print("\n[PER-FEATURE] top 10 discriminative (lowest overlap):")
    print(feat_df.head(10).to_string(index=False))
    print("\n[PER-FEATURE] bottom 5 (Benign/Attack nearly identical on these):")
    print(feat_df.tail(5).to_string(index=False))
    high_overlap = (feat_df["hist_overlap"] >= 0.9).sum()
    print(f"\n[PER-FEATURE] features with >=90% class-distribution overlap: "
          f"{high_overlap}/{len(feat_df)}")

    # 2) 特征子集下的冲突率:实证"删特征只会增加不可分样本"
    order = feat_df["feature"].tolist()  # 按判别力降序
    if args.subset_sizes.strip():
        sizes = [int(s) for s in args.subset_sizes.split(",") if s.strip()]
    else:
        d = X.shape[1]
        sizes = sorted({d, max(1, int(d * 0.8)), max(1, int(d * 0.6)),
                        max(1, int(d * 0.4)), max(1, int(d * 0.2)),
                        max(1, int(d * 0.1))}, reverse=True)
    rows = []
    for k in sizes:
        cols = order[:k]
        stats = collision_stats(X[cols].values, y)
        stats["top_k_features"] = k
        rows.append(stats)
        print(f"[SUBSET k={k:>3}] conflicting rows="
              f"{stats['rows_on_conflicting_vectors']:>8}  "
              f"irreducible-error lower bound="
              f"{stats['bayes_error_lower_bound_rows']:>8} "
              f"({100.0 * stats['bayes_error_lower_bound_rows'] / len(y):.2f}%)")
    sub_df = pd.DataFrame(rows)[
        ["top_k_features", "n_unique_vectors", "n_conflicting_vectors",
         "rows_on_conflicting_vectors", "bayes_error_lower_bound_rows"]
    ]
    sub_path = os.path.join(args.out_dir, "collision_vs_feature_subset.csv")
    sub_df.to_csv(sub_path, index=False)

    full_lb = sub_df.iloc[0]["bayes_error_lower_bound_rows"]
    small_lb = sub_df.iloc[-1]["bayes_error_lower_bound_rows"]
    print("\n[CONCLUSION]")
    print(f"  full {sizes[0]}-feature set : error floor >= {full_lb} rows "
          f"({100.0 * full_lb / len(y):.2f}%)")
    print(f"  top-{sizes[-1]} subset       : error floor >= {small_lb} rows "
          f"({100.0 * small_lb / len(y):.2f}%)")
    print("  Removing features is a projection: rows identical on ALL features stay")
    print("  identical on ANY subset, and previously-distinct rows can merge. The")
    print("  error floor is therefore monotonically non-decreasing as features are")
    print("  dropped. To separate the conflicting rows, ADD new features instead.")
    print(f"\n[DONE] wrote {feat_path} and {sub_path}")


if __name__ == "__main__":
    main()
