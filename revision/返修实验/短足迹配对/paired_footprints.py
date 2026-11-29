"""Pair network and host predictions on the same held-out file identifiers.

Runs a STRACE-only forest on the complete-case cohort using the window model's
train/test split. Reports tracing coverage separately for each available modality.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import beta


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENT = HERE.parent
LOW_GROUPS = ("missed_attack", "detected_attack", "benign")


def read_ids(path, key):
    data = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, encoding="utf-8-sig", dtype={key: str})
    if data[key].isna().any() or data[key].duplicated().any():
        raise ValueError(f"Missing or duplicate published ID in {path}")
    return data.set_index(key).sort_index()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_host(features, split, jobs):
    if not features.index.isin(split.index).all():
        raise ValueError("Unexpected feature IDs outside PCAP split")
    aligned = split.loc[features.index]
    if not np.array_equal(aligned.MalwareFamily, features.MalwareFamily) or not np.array_equal(aligned["架构"].str.lower(), features.Arch.str.lower()):
        raise ValueError("Split and features disagree on architecture or family")
    labels = features.MalwareFamily.str.casefold().ne("benign").astype(int)
    columns = [c for c in features if c.startswith("st_")]
    if not columns:
        raise ValueError("No STRACE features")
    x = features[columns].to_numpy(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite STRACE features")
    train = aligned["返修版组别"].eq("train").to_numpy()
    test = aligned["返修版组别"].eq("test").to_numpy()
    if set(labels.loc[train]) != {0, 1} or set(labels.loc[test]) != {0, 1}:
        raise ValueError("Both truth classes are required on train/test")
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=jobs)
    model.fit(x[train], labels.loc[train])
    scores = model.predict_proba(x[test])
    out = pd.DataFrame({"strace_score": scores[:, 1],
                        "strace_pred": model.classes_[np.argmax(scores, axis=1)]}, index=features.index[test])
    return out, {"strace_columns": columns, "n_train": int(train.sum()), "n_test": int(test.sum()),
                 "train_benign": int((labels.loc[train] == 0).sum()), "train_attack": int(labels.loc[train].sum())}


def assemble(pcap, inventory, split, host):
    if set(split.index[split["返修版组别"].eq("test")]) != set(pcap.index):
        raise ValueError("Expected an exhaustive PCAP test set")
    inv = inventory.loc[pcap.index]
    if not (
        np.array_equal(pcap.windows, inv["PCAP窗口数"])
        and np.array_equal(pcap.Arch.str.lower(), inv["架构"].str.lower())
        and np.array_equal(pcap.MalwareFamily, inv["家族"])
        and np.array_equal(pcap.MalwareFamily.str.casefold().ne("benign").astype(int), pcap.y_true)
        and set(pcap.pred_q30.unique()).issubset({0, 1})
    ):
        raise ValueError("PCAP predictions and raw inventory disagree")
    if set(host.index) != set(inv.index[inv["三模态齐全_1是"].eq(1)]):
        raise ValueError("Host prediction availability disagrees with measured complete-case participation")
    data = pcap[["Arch", "MalwareFamily", "y_true", "windows", "pred_q30"]].join(host)
    data["pcap_positive_fraction"] = pcap["positive_fraction"]
    data["sar_rows"] = inv["SAR行数"]
    data["strace_rows"] = inv["STRACE行数"]
    data["availability"] = inv["纳入或排除依据"]
    data["has_host_prediction"] = data.strace_pred.notna()
    data["strace_pred"] = data.strace_pred.astype("Int64")
    # True labels define diagnostic groups; benign controls include both detected and false-alarmed files.
    data["diagnostic_group"] = np.where(data.y_true.eq(0), "benign", np.where(data.pred_q30.eq(0), "missed_attack", "detected_attack"))
    return data


def compare(name, df):
    attack = df.y_true.eq(1)
    pcap = df.pred_q30.eq(1)
    ok = df.has_host_prediction
    host_pos = df.strace_pred.eq(1).fillna(False)
    row = {
        "scope": name, "ids": len(df), "benign_ids": int((~attack).sum()), "attack_ids": int(attack.sum()),
        "pcap_fp": int((~attack & pcap).sum()), "pcap_fn": int((attack & ~pcap).sum()),
        "complete_host_evaluable_ids": int(ok.sum()), "host_evaluable_benign": int((~attack & ok).sum()),
        "host_evaluable_attacks": int((attack & ok).sum()),
        "host_fp_on_evaluable": int((ok & ~attack & host_pos).sum()),
        "host_fn_on_evaluable": int((ok & attack & ~host_pos).sum()),
        "pcap_fn_host_evaluable": int((attack & ~pcap & ok).sum()),
        "pcap_fn_without_host_prediction": int((attack & ~pcap & ~ok).sum()),
        "rescued_fn_with_host": int((attack & ~pcap & ok & host_pos).sum()),
        "additional_benign_fp_with_host": int((~attack & ~pcap & ok & host_pos).sum()),
        "pcap_fp_corrected_by_host": int((~attack & pcap & ok & ~host_pos).sum()),
        "pcap_tp_missed_by_host": int((attack & pcap & ok & ~host_pos).sum()),
    }
    for field, success, total in [
        ("rescue_rate_among_evaluable_pcap_misses", row["rescued_fn_with_host"], row["pcap_fn_host_evaluable"]),
        ("additional_fp_rate_among_evaluable_pcap_correct_benign", row["additional_benign_fp_with_host"],
         int((~attack & ~pcap & ok).sum())),
    ]:
        row[field] = success / total if total else np.nan
        row[field + "_l95"] = (beta.ppf(.025, success, total - success + 1) if success else 0.0) if total else np.nan
        row[field + "_u95"] = (beta.ppf(.975, success + 1, total - success) if success < total else 1.0) if total else np.nan
    return row


def exact_match(low):
    """Triplets without replacement, matched on architecture and exact PCAP window count."""
    rng = np.random.default_rng(42)
    match = pd.Series(pd.NA, index=low.index, dtype="Int64")
    next_match = 1
    for _, stratum in low.sort_index().groupby(["Arch", "windows"], sort=True, observed=True):
        pools = [stratum.index[stratum.diagnostic_group.eq(g)].to_numpy() for g in LOW_GROUPS]
        n = min(map(len, pools))
        if not n:
            continue
        chosen_ids = np.arange(next_match, next_match + n)
        for pool in pools:
            match.loc[rng.choice(pool, n, replace=False)] = chosen_ids
        next_match += n
    return match


def activities(low):
    rows = []
    architectures = sorted(low.Arch.unique())
    for scope, available in (("all_interval_ids", low), ("arch_window_matched_triplets", low[low.matched_triplet.notna()])):
        for arch in ["ALL", *architectures]:
            region = available if arch == "ALL" else available[available.Arch.eq(arch)]
            for kind in LOW_GROUPS:
                group = region[region.diagnostic_group.eq(kind)]
                row = {"scope": scope, "arch": arch, "group": kind, "ids": len(group),
                       "complete_case_ids": int(group.has_host_prediction.sum()),
                       "unknown_ids": int(group.MalwareFamily.str.casefold().eq("unknown").sum())}
                for measurement in ["windows", "sar_rows", "strace_rows"]:
                    observed = group.loc[group[measurement] > 0, measurement]
                    row[measurement + "_available_ids"] = len(observed)
                    row[measurement + "_coverage"] = len(observed) / len(group) if len(group) else np.nan
                    for q, name in ((.25, "_q25"), (.5, "_median"), (.75, "_q75")):
                        row[measurement + name] = observed.quantile(q) if len(observed) else np.nan
                rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=EXPERIMENT / "多模态" / "features.parquet")
    ap.add_argument("--inventory", type=Path, default=ROOT / "返修数据核查" / "逐哈希样本清单.csv")
    ap.add_argument("--split", type=Path, default=ROOT / "返修数据核查" / "返修版哈希划分.csv")
    ap.add_argument("--pcap-pred", type=Path, default=EXPERIMENT / "窗口模型" / "run_seed42" / "evaluation" / "test_per_id_predictions.csv")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    features = read_ids(args.features, "Hash")
    inventory = read_ids(args.inventory, "原始Hash标识")
    split = read_ids(args.split, "Hash")
    pcap = read_ids(args.pcap_pred, "Hash")
    host, metadata = fit_host(features, split, args.jobs)
    data = assemble(pcap, inventory, split, host)
    low_mask = data.windows.between(11, 30)
    data["matched_triplet"] = exact_match(data[low_mask]).reindex(data.index)
    low = data[low_mask]
    complete = data.has_host_prediction
    summaries = [compare(name, frame) for name, frame in [
        ("all_pcap_test", data), ("complete_paired", data[complete]),
        ("all_11_30_windows", low), ("complete_11_30_windows", low[low.has_host_prediction]),
    ]]
    channels = []
    for (reason, fam), group in data.groupby(["availability", "MalwareFamily"], sort=True, observed=True):
        channels.append({"availability": reason, "family": fam, "ids": len(group),
                         "low_11_30_ids": int(group.windows.between(11, 30).sum()),
                         "pcap_fn": int((group.y_true.eq(1) & group.pred_q30.eq(0)).sum()),
                         "pcap_fp": int((group.y_true.eq(0) & group.pred_q30.eq(1)).sum())})
    paths = [args.features, args.inventory, args.split, args.pcap_pred]
    metadata.update({
        "sklearn": sklearn.__version__, "seed": 42, "trees": 200, "class_weight": "balanced",
        "feature_policy": "published STRACE aggregate columns only, complete cases; use training IDs only; no hyperparameter/threshold tuning; forest prediction argmax, ties benign",
        "test_scope": "identical held-out test IDs for network/host pair; missing host predictions reported separately. Known-label cohort excludes Unknown.",
        "network_rule": "PCAP flag from supplied q=30% file decision",
        "matching": "within (10,30] windows, form disjoint 1:1:1 missed attack, detected attack, benign triplets by architecture and exact window count before considering modality availability. Random draw within tied groups, seed 42.",
        "activity": "positive counts of published SAR/STRACE rows per file; missing observations excluded separately per modality; not activation proof or elapsed time",
        "conditional_rate_intervals": "two-sided 95% Clopper-Pearson, treating eligible held-out published identifiers as independent; descriptive within this dataset and fitted model",
        "matched_triplets": int(low.matched_triplet.nunique()),
        "input_sha256": {p.name: digest(p) for p in paths},
    })
    args.out.mkdir(parents=True, exist_ok=True)
    data.reset_index().to_parquet(args.out / "paired_test_predictions.parquet", index=False, compression="zstd")
    for name, rows in [("paired_model_errors.csv", summaries), ("coverage_by_family.csv", channels),
                       ("low_footprint_activities.csv", activities(low))]:
        pd.DataFrame(rows).to_csv(args.out / name, index=False, encoding="utf-8-sig")
    (args.out / "protocol.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False)); print("Matched triplets:", metadata["matched_triplets"])


if __name__ == "__main__":
    main()
