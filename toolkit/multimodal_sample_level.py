#!/usr/bin/env python3
"""Sample-level multimodal malware detection for CIC-YNU-IoTMal2026.

Fuses the three modalities the dataset ships per architecture —
pcap (network windows), sar (1-second system metrics), strace (syscalls) —
into ONE feature row per sample Hash, then evaluates:

  1. Stratified K-fold cross-validation for each modality and their fusions.
  2. Leave-one-arch-out generalisation (train on 3 architectures, test on the
     held-out one) when 2+ architectures are provided.

Why sample level: each binary produces tens to hundreds of traffic windows;
judging the binary by all of them together is the deployment-relevant unit,
neutralises individually benign-looking windows, and avoids the within-sample
leakage that a row-level random split introduces.

Expected layout per architecture directory (as distributed):
  <arch_dir>/**/pcap.parquet   <arch_dir>/**/sar.parquet   <arch_dir>/**/strace.parquet
  (CSV fallbacks pcap.csv / sar.csv / strace.csv are also accepted.)

Usage:
  python multimodal_sample_level.py --arch_dir x86:/data/x86 --arch_dir arm:/data/arm \
      --out_dir mm_out --cv_folds 5 --leave_one_arch_out

Outputs in --out_dir:
  fused_sample_features.parquet   one row per sample: all features + family/arch
  cv_results.csv                  K-fold metrics per feature set
  loao_results.csv                leave-one-arch-out metrics (if enabled)
  misclassified_samples.csv       out-of-fold errors of the full fusion model
  agg_<arch>_<modality>.parquet   cached per-arch aggregations
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

SAR_KEY_COLS = [
    "cpu-load[0].usr", "cpu-load[0].sys", "cpu-load[0].idle",
    "process-and-context-switch.proc", "process-and-context-switch.cswch",
    "paging.fault", "paging.majflt", "io.tps", "io.io-writes.wtps",
    "memory.memused-percent", "memory.dirty", "memory.anonpg",
    "kernel.file-nr", "kernel.inode-nr",
    "queue.runq-sz", "queue.plist-sz", "queue.ldavg-1",
    "network.net-sock.totsck", "network.net-sock.tcpsck",
    "network.net-sock.udpsck", "network.net-sock.rawsck",
    "network.net-tcp.active", "network.net-tcp.passive",
    "network.net-tcp.iseg", "network.net-tcp.oseg",
    "network.net-etcp.retrseg", "network.net-etcp.orsts",
    "network.net-udp.idgm", "network.net-udp.odgm", "network.net-icmp.omsg",
    "network.net-dev[1].rxpck", "network.net-dev[1].txpck",
    "network.net-dev[1].rxkB", "network.net-dev[1].txkB",
    "disk[0].tps", "disk[0].wr_sec",
]


# ------------------------------------------------------------------ discovery
def find_modality_file(arch_dir, name):
    for ext in (".parquet", ".csv"):
        hits = sorted(glob.glob(os.path.join(arch_dir, "**", name + ext), recursive=True))
        if hits:
            return hits[0]
    return None


def read_table(path, columns=None):
    if path.lower().endswith(".parquet"):
        return pq.read_table(path, columns=columns).to_pandas()
    df = pd.read_csv(path, usecols=columns)
    return df


# --------------------------------------------------------------- aggregations
def aggregate_pcap(path, cache):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df = read_table(path)
    lab = df.groupby("Hash")["MalwareFamily"].first().rename("family")
    num = df.drop(columns=[c for c in ["MalwareFamily", "Arch"] if c in df.columns])
    num = num.apply(pd.to_numeric, errors="coerce") if "Hash" not in num else num
    g = num.groupby("Hash")
    out = pd.concat(
        [
            g.mean(numeric_only=True).add_prefix("pc_m_"),
            g.std(numeric_only=True).fillna(0).add_prefix("pc_s_"),
            g.size().rename("pc_n_windows"),
            lab,
        ],
        axis=1,
    )
    out.to_parquet(cache)
    return out


def aggregate_sar(path, cache):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    if path.lower().endswith(".parquet"):
        avail = pq.ParquetFile(path).schema_arrow.names
    else:
        avail = pd.read_csv(path, nrows=0).columns.tolist()
    cols = [c for c in SAR_KEY_COLS if c in avail]
    if not cols:
        print(f"[WARN] sar: none of the key columns found in {path}; skipping sar")
        return None
    df = read_table(path, columns=cols + ["Hash"])
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    g = df.groupby("Hash")[cols]
    out = pd.concat(
        [g.mean().add_prefix("sa_m_"), g.max().add_prefix("sa_x_")], axis=1
    ).astype("float32")
    out.to_parquet(cache)
    return out


def aggregate_strace(path, cache, batch_rows=500_000):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    if path.lower().endswith(".parquet"):
        f = pq.ParquetFile(path)
        call_cols = [c for c in f.schema_arrow.names if c.startswith("Call_")]
        acc = None
        for b in f.iter_batches(batch_size=batch_rows, columns=call_cols + ["Hash"]):
            d = b.to_pandas()
            for c in call_cols:
                d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype("float32")
            s = d.groupby("Hash")[call_cols].sum()
            acc = s if acc is None else acc.add(s, fill_value=0)
            del d, s
    else:
        call_cols = [c for c in pd.read_csv(path, nrows=0).columns if c.startswith("Call_")]
        acc = None
        for d in pd.read_csv(path, usecols=call_cols + ["Hash"], chunksize=batch_rows):
            for c in call_cols:
                d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype("float32")
            s = d.groupby("Hash")[call_cols].sum()
            acc = s if acc is None else acc.add(s, fill_value=0)
    out = np.log1p(acc).astype("float32").add_prefix("st_")
    out.to_parquet(cache)
    return out


# ------------------------------------------------------------------ modelling
def make_model(seed):
    return RandomForestClassifier(
        n_estimators=400, random_state=seed, n_jobs=-1, class_weight="balanced"
    )


def metric_row(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "attack_recall": recall_score(y_true, y_pred, zero_division=0),
        "benign_recall": recall_score(1 - y_true, 1 - y_pred, zero_division=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arch_dir", action="append", required=True,
        help="ARCH:PATH pair, repeatable, e.g. --arch_dir x86:/data/x86",
    )
    ap.add_argument("--out_dir", default="./mm_out")
    ap.add_argument("--cv_folds", type=int, default=5)
    ap.add_argument("--leave_one_arch_out", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- per-arch aggregation
    frames = []
    for spec in args.arch_dir:
        arch, _, path = spec.partition(":")
        if not path:
            sys.exit(f"[ERROR] --arch_dir expects ARCH:PATH, got '{spec}'")
        files = {m: find_modality_file(path, m) for m in ["pcap", "sar", "strace"]}
        if files["pcap"] is None:
            sys.exit(f"[ERROR] no pcap file found under {path}")
        print(f"[{arch}] pcap={files['pcap']}")
        pcap = aggregate_pcap(files["pcap"], os.path.join(args.out_dir, f"agg_{arch}_pcap.parquet"))
        parts = [pcap.drop(columns=["family"])]
        if files["strace"]:
            st = aggregate_strace(files["strace"], os.path.join(args.out_dir, f"agg_{arch}_strace.parquet"))
            parts.append(st)
            print(f"[{arch}] strace samples={len(st)}")
        if files["sar"]:
            sa = aggregate_sar(files["sar"], os.path.join(args.out_dir, f"agg_{arch}_sar.parquet"))
            if sa is not None:
                parts.append(sa)
                print(f"[{arch}] sar samples={len(sa)}")
        fused = parts[0].join(parts[1:], how="inner")
        fused["family"] = pcap.loc[fused.index, "family"]
        fused["arch"] = arch
        print(f"[{arch}] fused samples={len(fused)}")
        frames.append(fused)

    data = pd.concat(frames)
    data.reset_index().rename(columns={"index": "Hash"}).to_parquet(
        os.path.join(args.out_dir, "fused_sample_features.parquet")
    )
    y = (data["family"].astype(str).str.strip().str.lower() != "benign").astype(int).values
    meta = data[["family", "arch"]].copy()
    Xall = data.drop(columns=["family", "arch"]).replace([np.inf, -np.inf], np.nan).fillna(0)
    print(f"\n[TOTAL] samples={len(y)} benign={(y == 0).sum()} attack={(y == 1).sum()} "
          f"features={Xall.shape[1]}")

    feature_sets = {"pcap": [c for c in Xall if c.startswith("pc_")]}
    if any(c.startswith("st_") for c in Xall):
        feature_sets["strace"] = [c for c in Xall if c.startswith("st_")]
        feature_sets["pcap+strace"] = feature_sets["pcap"] + feature_sets["strace"]
    if any(c.startswith("sa_") for c in Xall):
        feature_sets["sar"] = [c for c in Xall if c.startswith("sa_")]
        feature_sets["fusion_all"] = [c for c in Xall]

    # ---- stratified K-fold CV
    skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    rows, oof_err = [], []
    for name, cols in feature_sets.items():
        X = Xall[cols].values.astype("float32")
        fold_metrics = []
        for k, (tr, te) in enumerate(skf.split(X, y)):
            m = make_model(args.seed).fit(X[tr], y[tr])
            p = m.predict(X[te])
            fold_metrics.append(metric_row(y[te], p))
            if name == list(feature_sets)[-1]:
                bad = te[p != y[te]]
                for i in bad:
                    oof_err.append({
                        "Hash": data.index[i], "family": meta["family"].iloc[i],
                        "arch": meta["arch"].iloc[i], "y_true": int(y[i]), "fold": k,
                    })
        fm = pd.DataFrame(fold_metrics)
        row = {"feature_set": name, "n_features": len(cols)}
        for c in fm.columns:
            row[f"{c}_mean"] = fm[c].mean()
            row[f"{c}_std"] = fm[c].std()
        rows.append(row)
        print(f"[CV {name:>12}] acc={row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f} "
              f"macroF1={row['macro_f1_mean']:.4f} attack_recall={row['attack_recall_mean']:.4f} "
              f"benign_recall={row['benign_recall_mean']:.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "cv_results.csv"), index=False)
    pd.DataFrame(oof_err).to_csv(os.path.join(args.out_dir, "misclassified_samples.csv"), index=False)

    # ---- leave-one-arch-out
    if args.leave_one_arch_out and meta["arch"].nunique() >= 2:
        cols = feature_sets[list(feature_sets)[-1]]
        X = Xall[cols].values.astype("float32")
        loao = []
        for arch in sorted(meta["arch"].unique()):
            te = (meta["arch"] == arch).values
            m = make_model(args.seed).fit(X[~te], y[~te])
            p = m.predict(X[te])
            r = metric_row(y[te], p)
            r.update({"held_out_arch": arch, "n_test": int(te.sum())})
            loao.append(r)
            print(f"[LOAO hold={arch:>7}] acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} "
                  f"attack_recall={r['attack_recall']:.4f} benign_recall={r['benign_recall']:.4f}")
        pd.DataFrame(loao).to_csv(os.path.join(args.out_dir, "loao_results.csv"), index=False)

    print(f"\n[DONE] outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
