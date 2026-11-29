"""Expand the paired test to every PCAP test ID with STRACE, including SAR-missing IDs.

python extend_strace_coverage.py --dataset "D:/CIC-YNU-IoTMal Dataset 2026"
Run after prepare_multimodal.py and paired_footprints.py. Does not expand training.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from paired_footprints import HERE, ROOT, EXPERIMENT, compare, digest, fit_host, read_ids

sys.path.insert(0, str(EXPERIMENT / "多模态"))
from prepare_multimodal import ARCHES, load_sources, strace_features


def raw_test_trace(dataset, source_manifest, registry, test_ids, columns):
    pieces = []
    for arch in ARCHES:
        ref = registry.loc[(registry["架构"].str.lower() == arch) & registry["STRACE行数"].gt(0)]
        location, payload = load_sources(dataset, arch)["strace"]
        expected = source_manifest["inputs"][arch]["strace"]["sha256"]
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"STRACE file {location} differs from the input used for complete features")
        trace, _ = strace_features(pq.ParquetFile(io.BytesIO(payload)), ref["STRACE行数"])
        if not set(trace.columns).issubset(columns):
            raise ValueError("New syscall columns differ from the frozen training schema")
        test = trace.loc[trace.index.isin(test_ids)].reindex(columns=columns, fill_value=0.0)
        pieces.append(test)
    out = pd.concat(pieces, axis=0).sort_index().astype(np.float32)
    if not np.isfinite(out.to_numpy()).all() or out.index.has_duplicates:
        raise ValueError("Invalid expanded STRACE test features")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--features", type=Path, default=EXPERIMENT / "多模态" / "features.parquet")
    ap.add_argument("--inventory", type=Path, default=ROOT / "返修数据核查" / "逐哈希样本清单.csv")
    ap.add_argument("--split", type=Path, default=ROOT / "返修数据核查" / "返修版哈希划分.csv")
    ap.add_argument("--paired", type=Path, default=HERE / "results" / "paired_test_predictions.parquet")
    ap.add_argument("--out", type=Path, default=HERE / "strace_extension")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    complete = read_ids(args.features, "Hash")
    inventory = read_ids(args.inventory, "原始Hash标识")
    split = read_ids(args.split, "Hash")
    paired = read_ids(args.paired, "Hash")
    protocol_path = args.paired.parent / "protocol.json"
    first = json.loads(protocol_path.read_text(encoding="utf-8"))
    for original in [args.features, args.inventory, args.split]:
        if digest(original) != first["input_sha256"][original.name]:
            raise ValueError(f"Input differs from complete-case run: {original}")
    if set(paired.index) != set(split.index[split["返修版组别"].eq("test")]):
        raise ValueError("Incomplete base test inventory")
    columns = [c for c in complete if c.startswith("st_")]
    if columns != first["strace_columns"]:
        raise ValueError("Training column ordering changed")
    manifest_path = args.features.parent / "manifest.json"
    source_spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_x = raw_test_trace(args.dataset, source_spec, inventory, paired.index, columns)
    expected = inventory.loc[paired.index, "STRACE行数"].gt(0)
    if set(test_x.index) != set(expected.index[expected]):
        raise ValueError("Expanded coverage differs from the raw inventory")
    common = paired.index[paired.has_host_prediction]
    if not np.array_equal(complete.loc[common, columns].to_numpy(), test_x.loc[common].to_numpy()):
        raise ValueError("Rebuilt STRACE features differ on the original paired cases")
    meta = split.loc[test_x.index, ["架构", "MalwareFamily"]].rename(columns={"架构": "Arch"})
    train = complete.loc[split.loc[complete.index, "返修版组别"].eq("train"), ["Arch", "MalwareFamily", *columns]]
    # fit_host consumes training rows only, sorted exactly as in the original fit.
    data = pd.concat([train, meta.join(test_x)], axis=0).sort_index()
    pred, model = fit_host(data, split, args.jobs)
    if len(train) != first["n_train"] or model["n_train"] != first["n_train"]:
        raise ValueError("Frozen training cohort changed")
    pred0 = paired.loc[common, ["strace_score", "strace_pred"]].astype(float)
    if not np.array_equal(pred.loc[common].to_numpy(), pred0.to_numpy()):
        max_difference = np.abs(pred.loc[common].to_numpy() - pred0.to_numpy()).max()
        raise ValueError(f"Baseline probabilities or classes changed (max {max_difference})")
    prior = paired.pop("has_host_prediction")
    paired["previously_evaluable"] = prior
    paired = paired.drop(columns=["strace_score", "strace_pred"]).join(pred)
    paired["has_host_prediction"] = paired.strace_pred.notna()
    paired["strace_pred"] = paired.strace_pred.astype("Int64")
    short = paired.windows.between(11, 30)
    newly = paired.has_host_prediction & ~prior
    groups = [("all_pcap_test", paired), ("all_strace_available", paired[paired.has_host_prediction]),
              ("newly_evaluable_sar_missing", paired[newly]), ("all_11_30_windows", paired[short])]
    sums = pd.DataFrame([compare(name, sub) for name, sub in groups])
    sums.rename(columns={"complete_host_evaluable_ids": "strace_evaluable_ids"}, inplace=True)
    absent_fn = paired.loc[~paired.has_host_prediction & paired.pred_q30.eq(0) & paired.y_true.eq(1)]
    args.out.mkdir(parents=True, exist_ok=True)
    paired.reset_index().to_parquet(args.out / "strace_coverage_predictions.parquet", compression="zstd", index=False)
    sums.to_csv(args.out / "strace_coverage_errors.csv", encoding="utf-8-sig", index=False)
    spec = {
        "base_protocol_sha256": digest(protocol_path), "base_predictions_sha256": digest(args.paired),
        "source_manifest_sha256": digest(manifest_path), "n_train": len(train),
        "n_pcap_test": len(paired), "n_previous_paired": len(common), "n_all_strace_test": len(pred),
        "n_added": int(newly.sum()), "unchanged_test_probabilities_and_decisions": len(common),
        "remaining_pcap_misses_without_strace_by_family": absent_fn.MalwareFamily.value_counts().to_dict(),
        "policy": "Original complete-case STRACE-only RF refit on exactly the same training IDs and schema; raw test STRACE aggregation expanded independently of SAR; PCAP scores and test membership fixed.",
    }
    (args.out / "protocol.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(spec, ensure_ascii=False), flush=True)
    print(sums[["scope", "ids", "pcap_fn", "strace_evaluable_ids", "pcap_fn_host_evaluable", "rescued_fn_with_host",
                "additional_benign_fp_with_host", "host_fp_on_evaluable", "host_fn_on_evaluable"]].to_string(index=False))


if __name__ == "__main__":
    main()
