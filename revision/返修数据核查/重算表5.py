"""由原始 PCAP 表重算原稿表 5，另给同一抽样中按家族分组的描述性对照。

用法: python 重算表5.py "D:\\CIC-YNU-IoTMal Dataset 2026"
依赖: numpy、pandas、pyarrow、scikit-learn。只读取数据，不调用数据集中的程序。
公开实现及 E4 启动参数的版本为 ac4eb87a2a501c1ddccdf4fcd398e2109b81c97a:
https://github.com/gengarbypass/iotmal-audit-toolkit2/blob/ac4eb87a2a501c1ddccdf4fcd398e2109b81c97a/toolkit/feature_overlap_analysis.py
https://github.com/gengarbypass/iotmal-audit-toolkit2/blob/ac4eb87a2a501c1ddccdf4fcd398e2109b81c97a/toolkit/run_paper_experiments.sh

E4 的 --max_rows 0 保留全量母体；逐特征计算仍从合并后的原始窗口抽 200,000 行。
本文重算按 ARM / MIPS / MIPSEL / x86 顺次拼接，各分表保留原始行序。
单变量 AUC 报 max(AUC,1-AUC)；每对类别独立确定 64 个等宽箱，共用箱边界。
家族对照复用同一抽样的良性窗口，将 Mirai 或其他已归属攻击家族单独与之比较。
"""
import argparse
import io
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score


ARCHITECTURES = ("arm", "mips", "mipsel", "x86")
SEED = 42
SAMPLE = 200_000


def open_pcap(root, arch):
    directory = root / arch
    matches = list(directory.rglob("pcap.parquet"))
    if len(matches) == 1:
        return pq.ParquetFile(matches[0])
    if matches:
        raise ValueError(f"{arch}: ambiguous pcaps: {matches}")
    with tarfile.open(directory / "Parquet Format.tar.xz", "r|xz") as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name == "pcap.parquet":
                with archive.extractfile(member) as stream:
                    return pq.ParquetFile(io.BytesIO(stream.read()))
    raise ValueError(f"{arch}: pcap.parquet missing")


def collect_sample(root):
    files = [open_pcap(root, arch) for arch in ARCHITECTURES]
    excluded = {"Hash", "MalwareFamily", "Arch"}
    features = [c for c in files[0].schema_arrow.names if c not in excluded]
    for file in files:
        if set(file.schema_arrow.names) - excluded != set(features):
            raise ValueError("Architecture feature lists differ; check column alignment.")
    total = sum(f.metadata.num_rows for f in files)
    positions = np.sort(np.random.default_rng(SEED).choice(total, min(total, SAMPLE), replace=False))
    minima = np.full(len(features), np.inf)
    maxima = np.full(len(features), -np.inf)
    samples, labels = [], []
    offset = 0
    for file in files:
        for batch in file.iter_batches(batch_size=65536, columns=[*features, "MalwareFamily"]):
            df = batch.to_pandas()
            values = df[features].to_numpy(dtype=np.float64, copy=True)
            np.nan_to_num(values, copy=False, nan=0, posinf=0, neginf=0)
            minima = np.minimum(minima, values.min(axis=0))
            maxima = np.maximum(maxima, values.max(axis=0))
            ends = positions.searchsorted([offset, offset + len(df)])
            indices = positions[ends[0]:ends[1]] - offset
            samples.append(values[indices].astype(np.float32))
            families = df["MalwareFamily"].iloc[indices].astype("string").fillna("unknown")
            labels.append(families.str.strip().str.lower().to_numpy(dtype=str))
            offset += len(df)
    if offset != total or sum(len(a) for a in labels) != len(positions):
        raise ValueError("Incomplete read or sample.")
    varying = minima != maxima
    removed = [f for f, keep in zip(features, varying) if not keep]
    print(f"population={total}, sample={len(positions)}, constant_features={removed}")
    return np.asarray(features)[varying], np.concatenate(samples)[:, varying], np.concatenate(labels), total


def overlap(benign, attack):
    q_benign = np.quantile(benign, [0.001, 0.999])
    q_attack = np.quantile(attack, [0.001, 0.999])
    lo = float(min(q_benign[0], q_attack[0]))
    hi = float(max(q_benign[1], q_attack[1]))
    if lo == hi:
        lo = float(min(benign.min(), attack.min()))
        hi = float(max(benign.max(), attack.max()))
        if lo == hi:
            return 1.0
    edges = np.linspace(lo, hi, 65)
    a = np.histogram(np.clip(benign, lo, hi), bins=edges)[0]
    b = np.histogram(np.clip(attack, lo, hi), bins=edges)[0]
    return float(np.minimum(a / a.sum(), b / b.sum()).sum())


def recompute(root, output):
    features, values, family, total = collect_sample(root)
    benign = np.array(["benign" in f or f in {"normal", "0", "false"} for f in family])
    attack = ~benign
    mirai = family == "mirai"
    other_known = attack & ~mirai & ~np.isin(family, ["unknown", ""])
    if not all(mask.any() for mask in (benign, attack, mirai, other_known)):
        raise ValueError("A requested comparison group has no sampled windows.")
    results = []
    for feature, column in zip(features, values.T):
        auc = float(roc_auc_score(attack, column))
        coefficient = overlap(column[benign], column[attack])
        results.append({
            "特征": feature, "全攻击对良性_重叠度": coefficient,
            "方向无关AUC": max(auc, 1.0 - auc), "原方向AUC_高值指向攻击": auc,
            "重叠度达到0.9": int(coefficient >= 0.9),
            "Mirai对良性_重叠度": overlap(column[benign], column[mirai]),
            "其他已归属攻击家族对良性_重叠度": overlap(column[benign], column[other_known]),
        })
    result = pd.DataFrame(results).sort_values(["方向无关AUC", "特征"], ascending=[False, True])
    for name, count in (("母体窗口数", total), ("抽样种子", SEED), ("抽样窗口数", len(family)),
                        ("抽样良性窗口", benign.sum()), ("抽样攻击窗口_含Unknown", attack.sum()),
                        ("抽样Mirai窗口", mirai.sum()), ("抽样其他已归属攻击窗口", other_known.sum())):
        result[name] = count
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        result.to_csv(tmp, index=False, encoding="utf-8-sig", float_format="%.12g")
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"overlap >= 0.9: {result['重叠度达到0.9'].sum()}/{len(result)}")
    displayed = ["syn_flag_number", "syn_count", "TCP", "IGMP", "ece_flag_number", "cwr_flag_number"]
    print(result.set_index("特征").loc[displayed].iloc[:, :2].to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("表5_特征重叠.csv"))
    args = parser.parse_args()
    recompute(args.dataset, args.output)
