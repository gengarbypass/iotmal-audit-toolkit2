"""Evaluate a frozen window classifier on held-out published sample identifiers.

python evaluate_window.py --pred-dir run_seed42 --split-file SPLIT.csv
Writes the two group-split/Unknown-as-attack cells of Table 4 and Tables 2, 6–8.
Readers may use the validation-selected q recorded in q_sensitivity.csv; the main
protocol retains the pre-specified q=0.30, independent of validation/test results.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta


Q_PCT = (10, 20, 30, 40, 50)
FPR_DENOM = (1000, 10000, 100000)
BOOT_KEYS = ("macro_f1", "attack_recall", "benign_fpr")
IDENTITY = ("Hash", "Arch", "MalwareFamily", "y_true")


def ratio(a, b):
    """Scalar or vectorized ratio with NaN for an empty denominator."""
    x, y = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y != 0)


def summary(counts):
    """Confusion counts are always ordered TN, FP, FN, TP."""
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    n = tn + fp + fn + tp
    mcc_den = np.sqrt((tn + fp) * (tn + fn) * (tp + fp) * (tp + fn))
    return {
        "accuracy": ratio(tn + tp, n),
        "macro_f1": (ratio(2 * tn, 2 * tn + fp + fn) + ratio(2 * tp, 2 * tp + fp + fn)) / 2,
        "mcc": ratio(tn * tp - fp * fn, mcc_den),
        "attack_recall": ratio(tp, tp + fn),
        "benign_fpr": ratio(fp, fp + tn),
    }


def point(counts):
    row = {name: int(n) for name, n in zip(("tn", "fp", "fn", "tp"), counts)}
    row["n"] = sum(row.values())
    row.update({name: float(value) for name, value in summary(counts).items()})
    return row


def confusion_by_hash(binary, n_total, n_pos):
    """Each row represents one file; n_total/n_pos may be file or window units."""
    is_attack = binary.y_true.to_numpy() == 1
    n_total = np.asarray(n_total, dtype=np.int64)
    n_pos = np.asarray(n_pos, dtype=np.int64)
    n_neg = n_total - n_pos
    return np.stack((n_neg * ~is_attack, n_pos * ~is_attack, n_neg * is_attack, n_pos * is_attack), axis=1)


def decisions(binary, pct):
    # Integer arithmetic also handles exactly q times a file's window count.
    return binary.positive_windows.to_numpy() * 100 >= binary.windows.to_numpy() * pct


def read_predictions(path, split):
    df = pd.read_parquet(path)
    required = {*IDENTITY, "score", "split"}
    if not required.issubset(df):
        raise ValueError(f"{path} missing {required - set(df)}")
    if df.empty or df[list(required)].isna().any().any():
        raise ValueError(f"Empty input or null values in {path}")
    if not (df["split"] == split).all() or set(df.y_true.unique()) != {0, 1}:
        raise ValueError(f"{path}: expected only {split} rows and both truth classes")
    df["score"] = df.score.astype("float64")
    if not df.score.between(0, 1).all():
        raise ValueError(f"{path}: invalid probability")
    if not ((df.MalwareFamily.str.casefold() != "benign").astype(int) == df.y_true).all():
        raise ValueError(f"{path}: expected Unknown-as-attack family/label policy")
    if "row_id" in df and (df.row_id.isna().any() or df.row_id.duplicated().any()):
        raise ValueError(f"{path}: repeated or missing row_id")
    return df


def per_file(df, tau):
    grouped = df.assign(flag=df.score >= tau).groupby("Hash", sort=True, observed=True)
    if not grouped[["Arch", "MalwareFamily", "y_true"]].nunique().eq(1).all().all():
        raise ValueError("One Hash has conflicting metadata")
    out = grouped.agg(Arch=("Arch", "first"), MalwareFamily=("MalwareFamily", "first"),
                      y_true=("y_true", "first"), windows=("score", "size"),
                      positive_windows=("flag", "sum"), mean_score=("score", "mean"))
    out["positive_fraction"] = out.positive_windows / out.windows
    out["pred_q30"] = decisions(out, 30).astype(int)
    out["pred_mean"] = (out.mean_score >= tau).astype(int)
    return out


def validate_split(split_path, val, test):
    if not val.index.intersection(test.index).empty:
        raise ValueError("Validation/test share a Hash")
    if not split_path:
        return
    manifest = pd.read_csv(split_path, encoding="utf-8-sig", dtype={"Hash": str})
    if manifest.Hash.isna().any() or manifest.Hash.duplicated().any():
        raise ValueError("Split manifest must contain one row per Hash")
    for name, frame in (("validation", val), ("test", test)):
        expected = manifest[manifest["返修版组别"].eq(name)].set_index("Hash")
        if set(expected.index) != set(frame.index):
            raise ValueError(f"{name}: ID set differs from split manifest")
        expected = expected.loc[frame.index]
        if not (
            np.array_equal(expected["PCAP窗口数"], frame.windows)
            and np.array_equal(expected["MalwareFamily"], frame.MalwareFamily)
            and np.array_equal(expected["架构"].str.casefold(), frame.Arch.str.casefold())
        ):
            raise ValueError(f"{name}: window counts, architecture or family differs from split manifest")


def resample_sums(values, y, reps, seed):
    """Resample intact files within each truth class, using the same draws across columns."""
    values = np.asarray(values)
    result = np.zeros((reps, values.shape[1]), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for label in (0, 1):
        sub = values[y == label]
        if not len(sub):
            raise ValueError("File bootstrap needs both classes")
        for start in range(0, reps, 32):
            stop = min(start + 32, reps)
            idx = rng.integers(len(sub), size=(stop - start, len(sub)))
            result[start:stop] += sub[idx].sum(axis=1)
    return result


def ci(value):
    value = np.asarray(value, dtype=float)
    valid = value[np.isfinite(value)]
    if not len(valid):
        return math.nan, math.nan
    return tuple(float(x) for x in np.quantile(valid, [0.025, 0.975]))


def add_bootstrap(row, sims):
    for key in BOOT_KEYS:
        row[key + "_l95"], row[key + "_u95"] = ci(sims[key])
    return row


def exact_interval(k, n):
    if n == 0:
        return math.nan, math.nan
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def fixed_fpr_table(val, test, binary, reps, seed):
    benign_val = np.sort(val.loc[val.y_true.eq(0), "score"].to_numpy())
    benign_test = binary.y_true.eq(0)
    y = binary.y_true.to_numpy()
    nwin = binary.windows.to_numpy()
    rows, matrices = [], []
    for denom in FPR_DENOM:
        budget = len(benign_val) // denom
        # Under score >= tau, excluding the (budget+1)-th highest benign score
        # keeps every tie together; nextafter permits all admissible higher scores.
        tau = float(np.nextafter(benign_val[-budget - 1], np.inf))
        fp_val = int((benign_val >= tau).sum())
        if fp_val > budget:
            raise AssertionError("Validation FP allowance exceeded")
        flags = (test.score >= tau).groupby(test.Hash, sort=False, observed=True).sum()
        flags = flags.reindex(binary.index).to_numpy(np.int64)
        grouped = confusion_by_hash(binary, nwin, flags)
        counts = point(grouped.sum(axis=0))
        fp_id = int((flags[benign_test] > 0).sum())
        n_id = int(benign_test.sum())
        fp_id_upper = 1 - 0.05 ** (1 / n_id) if fp_id == 0 else math.nan
        row = {
            "target_window_fpr": 1 / denom, "threshold": tau, "threshold_float64_hex": tau.hex(),
            "validation_benign_windows": len(benign_val), "validation_fp_budget": budget,
            "validation_actual_fp": fp_val, "validation_actual_fpr": fp_val / len(benign_val),
            "test_benign_windows": counts["tn"] + counts["fp"], "test_fp_windows": counts["fp"],
            "test_empirical_resolution": 1 / (counts["tn"] + counts["fp"]),
            "test_actual_fpr": counts["benign_fpr"], "test_attack_windows": counts["tp"] + counts["fn"],
            "test_tp_windows": counts["tp"], "test_attack_recall": counts["attack_recall"],
            "test_benign_ids": n_id, "test_benign_ids_any_fp_window": fp_id,
            "test_any_fp_file_rate": fp_id / n_id,
            "zero_event_any_fp_file_upper95_one_sided": fp_id_upper,
        }
        rows.append(row)
        matrices.append(grouped)
    draws = resample_sums(np.hstack(matrices), y, reps, seed)
    for i, row in enumerate(rows):
        sims = summary(draws[:, 4 * i : 4 * (i + 1)])
        row["test_attack_recall_l95"], row["test_attack_recall_u95"] = ci(sims["attack_recall"])
        # All-zero FPR bootstrap draws provide no estimate of the unseen-event upper bound.
        if row["test_fp_windows"] == 0:
            row["test_actual_fpr_l95"] = row["test_actual_fpr_u95"] = math.nan
        else:
            row["test_actual_fpr_l95"], row["test_actual_fpr_u95"] = ci(sims["benign_fpr"])
    return rows


def q_sweep(val, test):
    rows = []
    for pct in Q_PCT:
        vm = point(confusion_by_hash(val, np.ones(len(val)), decisions(val, pct)).sum(axis=0))
        pred = decisions(test, pct)
        tm = point(confusion_by_hash(test, np.ones(len(test)), pred).sum(axis=0))
        low = test.y_true.eq(1) & test.windows.between(11, 30)
        misses = int((~pred & low).sum())
        rows.append({"q": pct / 100, "validation_macro_f1": vm["macro_f1"], **tm,
                     "attacks_11_30_windows": int(low.sum()), "missed_in_11_30": misses,
                     "miss_rate_11_30": float(ratio(misses, low.sum()))})
    best = min(rows, key=lambda r: (-r["validation_macro_f1"], abs(r["q"] - .3), r["q"]))
    for row in rows:
        row["selected_on_validation"] = row is best
    return rows


def stratified_breakdowns(test):
    families = []
    for name, group in test.groupby("MalwareFamily", sort=True, observed=True):
        correct = int((group.y_true == group.pred_q30).sum())
        lo, hi = exact_interval(correct, len(group))
        families.append({"family": name, "ids": len(group), "correct_ids": correct,
                         "missed_or_false_alarm_ids": len(group) - correct, "correct_rate": correct / len(group),
                         "correct_rate_l95": lo, "correct_rate_u95": hi,
                         "metric": "specificity" if group.y_true.iloc[0] == 0 else "assigned_attack_detection"})
    attack = test[test.y_true.eq(1)].copy()
    attack["bin"] = pd.cut(attack.windows, [0, 5, 10, 30, 100, 300, np.inf],
                           labels=["(0,5]", "(5,10]", "(10,30]", "(30,100]", "(100,300]", ">300"])
    groups = []
    for name, group in attack.groupby("bin", observed=False, sort=True):
        missed = int(group.pred_q30.eq(0).sum())
        lo, hi = exact_interval(missed, len(group))
        groups.append({"window_count_bin": str(name), "attack_ids": len(group), "missed_ids": missed,
                       "miss_rate": float(ratio(missed, len(group))), "miss_rate_l95": lo, "miss_rate_u95": hi})
    return families, groups


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", required=True, type=Path)
    ap.add_argument("--split-file", type=Path)
    ap.add_argument("--output", type=Path, help="Default: <pred-dir>/evaluation")
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261129)
    args = ap.parse_args()
    if args.bootstrap_reps < 1:
        raise ValueError("bootstrap-reps must be positive")
    inp = args.pred_dir
    val_path = inp / "validation_predictions.parquet"
    test_path = inp / "test_predictions.parquet"
    threshold_path = inp / "window_threshold.json"
    spec = json.loads(threshold_path.read_text(encoding="utf-8-sig"))
    tau = float(spec["window_threshold"])
    if not (0 <= tau <= 1):
        raise ValueError("Stored decision threshold is not in [0, 1]")
    val = read_predictions(val_path, "validation")
    test = read_predictions(test_path, "test")
    if "row_id" in test and "row_id" in val and np.intersect1d(val.row_id, test.row_id).size:
        raise ValueError("Validation/test row IDs overlap")
    binary = per_file(test, tau)
    bval = per_file(val, tau)
    validate_split(args.split_file, bval, binary)
    yi = binary.y_true.to_numpy()
    one = np.ones(len(binary), dtype=np.int64)
    window_counts = confusion_by_hash(binary, binary.windows, binary.positive_windows)
    file_counts = confusion_by_hash(binary, one, binary.pred_q30)
    mean_counts = confusion_by_hash(binary, one, binary.pred_mean)
    keep = binary.MalwareFamily.str.casefold().ne("unknown").to_numpy()[:, None]
    mats = [window_counts, file_counts, mean_counts, window_counts * keep, file_counts * keep]
    draws = resample_sums(np.hstack(mats), yi, args.bootstrap_reps, args.bootstrap_seed)
    sims = [summary(draws[:, i * 4 : (i + 1) * 4]) for i in range(len(mats))]
    metrics = [add_bootstrap(point(m.sum(axis=0)), s) for m, s in zip(mats, sims)]
    for idx in (1, 2, 4):
        result = metrics[idx]
        if result["fp"] == 0 and result["tn"] > 0:
            result["zero_fp_id_upper95_one_sided"] = -math.expm1(math.log(.05) / result["tn"])
    fpr = fixed_fpr_table(val, test, binary, args.bootstrap_reps, args.bootstrap_seed)
    rows2 = [{"rule": n, "window_threshold": tau, **metrics[i]} for i, n in [(1, "positive_fraction>=0.30"), (2, "mean_score>=tau")]]
    rows4 = [{"split": "group_by_published_id", "unknown_policy": "as_attack", "level": level,
              **metrics[i], "attack_recall_at_validation_fpr_budget_1e-3": fpr[0]["test_attack_recall"] if i == 0 else None}
             for i, level in enumerate(("window", "per_id_q30"))]
    unknown = []
    for level, ai, ki in [("window", 0, 3), ("per_id_q30", 1, 4)]:
        for name, i in [("all_as_attack", ai), ("exclude_unknown_test_ids_only", ki)]:
            unknown.append({"level": level, "policy": name, **metrics[i]})
        diff = {"level": level, "policy": "known_minus_all_paired_delta"}
        for key in BOOT_KEYS:
            diff[key] = metrics[ki][key] - metrics[ai][key]
            diff[key + "_l95"], diff[key + "_u95"] = ci(sims[ki][key] - sims[ai][key])
        unknown.append(diff)
    family, misses = stratified_breakdowns(binary)
    gap = metrics[0]["attack_recall"] - metrics[1]["attack_recall"]
    gap_lo, gap_hi = ci(sims[0]["attack_recall"] - sims[1]["attack_recall"])
    output = args.output or inp / "evaluation"
    output.mkdir(exist_ok=True, parents=True)
    arrays = {"table2_aggregation.csv": rows2, "table4_group_as_attack.csv": rows4,
              "table6_miss_by_window_count.csv": misses, "table7_fixed_fpr.csv": fpr,
              "table8_by_family.csv": family, "q_sensitivity.csv": q_sweep(bval, binary),
              "unknown_same_predictions.csv": unknown}
    for name, rows in arrays.items():
        pd.DataFrame(rows).to_csv(output / name, index=False, encoding="utf-8-sig")
    binary.reset_index().to_csv(output / "test_per_id_predictions.csv", index=False, encoding="utf-8-sig")
    meta = {
        "window_threshold": tau, "window_threshold_source": spec, "validation_windows": len(val),
        "test_windows": len(test), "validation_ids": len(bval), "test_ids": len(binary),
        "bootstrap_replicates": args.bootstrap_reps, "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_unit": "published Hash; resample intact files within true class, fixed fitted model and threshold",
        "bootstrap_ci": "2.5% and 97.5% percentiles, conditional on this held-out set and one training seed",
        "family_and_footprint_ci": "two-sided exact Clopper-Pearson by sample ID",
        "zero_event_file_upper_bound": "one-sided exact 95% bound on probability a benign file has any flagged window, assuming independent benign IDs; not a per-window FPR interval",
        "zero_fp_id_upper95_one_sided": "exact upper bound for the corresponding per-ID decision rule, conditional on independent benign IDs; the constant-zero percentile interval does not establish zero population risk",
        "window_minus_file_attack_recall": gap, "gap_l95": gap_lo, "gap_u95": gap_hi,
        "q_selection_ties": "highest validation macro-F1, then nearest 30%, then smaller q",
        "fpr_threshold_method": "next float64 above (floor(target*validation_benign_n)+1)-th largest benign validation score; compare with >= in float64",
        "input_sha256": {p.name: fingerprint(p) for p in [val_path, test_path, threshold_path] + ([args.split_file] if args.split_file else [])},
    }
    (output / "evaluation.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(test):,} test windows / {len(binary):,} identifiers; output: {output}")
    print(pd.DataFrame(rows4)[["level", "n", "tn", "fp", "fn", "tp", "macro_f1", "attack_recall"]].to_string(index=False))


if __name__ == "__main__":
    main()
