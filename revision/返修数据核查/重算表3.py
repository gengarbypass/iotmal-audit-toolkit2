"""按新划分重算 PCAP 跨集重复，不训练模型。

用法：python 重算表3.py "D:\\CIC-YNU-IoTMal Dataset 2026"
本次复算环境：numpy 2.4.6、pyarrow 24.0.0、scikit-learn 1.9.0。
数据始终只读，CSV 输出至脚本同目录。Hash 始终保留发布版原始字符串；
部分值是场景名称，“跨标识”并不等同于已经核验二进制内容的差异。
输入顺序固定为 arm、mips、mipsel、x86，各自保持原 Parquet 行序。按源码
binary_cnn_bilstm_attention_v3.py 的窗口输入口径，非有限值及空值归零，
再转 float32。统一正负零。不做缩放、采样或标签排除。全域恒定列不改变
向量的等价关系；按完整 39 列排列的实际字节比较，未使用摘要作为相等判据。
全部窗口参与比较。行随机按良性/其余分层，以 seed 42 取 20% 测试；
分组方案按 Hash 以 seed 42 取 20% 外层测试，余下哈希以 seed 43 取
1/8 作验证。表中区分整个外层开发池与内部独立训练组，比例的分母均为
该行受检窗口数。特征一致只表明选定特征空间中数值相同。
公开窗口预处理代码：
https://github.com/gengarbypass/iotmal-audit-toolkit2/blob/main/toolkit/binary_cnn_bilstm_attention_v3.py
"""
import argparse
import csv
import tarfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit, train_test_split


ARCHITECTURES = ("arm", "mips", "mipsel", "x86")
FEATURES = (
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
    "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min",
    "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
)
BATCH = 65_536


@contextmanager
def pcap_source(root, arch):
    folder = root / arch
    found = list(folder.rglob("pcap.parquet"))
    if len(found) == 1:
        yield pq.ParquetFile(found[0])
        return
    archive_path = folder / "Parquet Format.tar.xz"
    if found or not archive_path.is_file():
        raise ValueError(f"Expected one PCAP source in {folder}, found {found}")
    with tarfile.open(archive_path, "r|xz") as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name.lower() == "pcap.parquet":
                yield pq.ParquetFile(pa.BufferReader(archive.extractfile(member).read()))
                return
    raise ValueError(f"PCAP missing in {archive_path}")


def load_windows(root, scratch):
    total = 0
    for arch in ARCHITECTURES:
        with pcap_source(root, arch) as src:
            total += src.metadata.num_rows
    features = np.memmap(scratch, mode="w+", shape=(total, len(FEATURES)), dtype="<f4")
    ids = np.empty(total, np.int32)
    by_hash = {}
    family_by_hash = {}
    arches_by_hash = {}
    # extrema before float32 casting describe removed columns in the public pipeline
    min_values = np.full(len(FEATURES), np.inf)
    max_values = np.full(len(FEATURES), -np.inf)
    replaced = 0
    cursor = 0
    for arch in ARCHITECTURES:
        with pcap_source(root, arch) as src:
            observed = [c for c in src.schema_arrow.names if c not in ("Hash", "MalwareFamily", "Arch")]
            if observed != list(FEATURES):
                raise ValueError(f"Unexpected feature order in {arch}: {observed}")
            for batch in src.iter_batches(batch_size=BATCH, columns=["Hash", "MalwareFamily", *FEATURES]):
                table = pa.Table.from_batches([batch])
                labels = table.select(["Hash", "MalwareFamily"]).group_by(["Hash", "MalwareFamily"]).aggregate([])
                for h, family in zip(labels[0].to_pylist(), labels[1].to_pylist()):
                    if not isinstance(h, str) or not h:
                        raise ValueError(f"Missing released sample identifier {h!r}")
                    if not family or family_by_hash.setdefault(h, family) != family:
                        raise ValueError(f"Missing or conflicting family for {h}")
                    by_hash.setdefault(h, len(by_hash))
                    arches_by_hash.setdefault(h, set()).add(arch)
                dic = batch.column(0).dictionary_encode()
                mapping = np.array([by_hash[h] for h in dic.dictionary.to_pylist()], np.int32)
                end = cursor + batch.num_rows
                ids[cursor:end] = mapping[dic.indices.to_numpy()]
                for j, name in enumerate(FEATURES):
                    values = table[name].chunk(0).to_numpy(zero_copy_only=False)
                    bad = ~np.isfinite(values)
                    if np.any(bad):
                        replaced += int(np.count_nonzero(bad))
                        values = np.where(bad, 0, values)
                    min_values[j] = min(min_values[j], np.min(values))
                    max_values[j] = max(max_values[j], np.max(values))
                    col = features[cursor:end, j]
                    col[:] = values
                    if not np.isfinite(col).all():
                        raise ValueError("Non-finite value after float32 conversion")
                    col[col == 0] = 0  # normalize IEEE signed zero
                cursor = end
    assert cursor == total
    names = sorted(by_hash)
    remap = np.empty(len(names), np.int32)
    for new, name in enumerate(names):
        remap[by_hash[name]] = new
    constant = [name for name, lo, hi in zip(FEATURES, min_values, max_values) if lo == hi]
    return features, remap[ids], names, family_by_hash, arches_by_hash, constant, replaced


def group_equal_rows(features):
    # Sorting complete fixed-width records is collision-free. Compare neighboring
    # records in blocks to avoid making an additional full copy of the matrix.
    records = features.view(np.dtype((np.void, features.shape[1] * features.itemsize))).reshape(-1)
    order = np.argsort(records, kind="stable")
    groups = np.empty(len(order), np.int32)
    last_group = -1
    for i in range(0, len(order), BATCH):
        ix = order[i:i+BATCH]
        block = records[ix]
        start = np.empty(len(ix), bool)
        start[0] = i == 0 or block[0] != records[order[i-1]]
        start[1:] = block[1:] != block[:-1]
        chunk_groups = np.cumsum(start, dtype=np.int32) + last_group
        groups[ix] = chunk_groups
        last_group = int(chunk_groups[-1])
    return groups


def make_splits(ids, names, families):
    # sklearn GroupShuffleSplit first sorts the unique group labels. Splitting
    # these once and broadcasting to windows gives the same outer assignment.
    keys = np.array(names)
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=.20, random_state=42).split(keys, groups=keys))
    train_local, val_local = next(GroupShuffleSplit(n_splits=1, test_size=.125, random_state=43).split(keys[dev], groups=keys[dev]))
    split = np.full(len(keys), "test", dtype="U10")
    split[dev[train_local]] = "train"
    split[dev[val_local]] = "validation"
    assert len(dev) + len(test) == len(keys) and np.all(split[test] == "test")
    targets = np.array([families[name].strip().lower() != "benign" for name in names])[ids]
    row_dev, row_test = train_test_split(np.arange(len(ids), dtype=np.int32), test_size=.2, random_state=42, stratify=targets)
    return split, row_dev, row_test


def compare(split_type, reference_name, test_name, ref, test, ids, groups):
    assert np.intersect1d(ref, test).size == 0
    n_vectors = int(groups.max()) + 1
    low = np.full(n_vectors, len(ids), dtype=np.int32)
    high = np.full(n_vectors, -1, dtype=np.int32)
    np.minimum.at(low, groups[ref], ids[ref])
    np.maximum.at(high, groups[ref], ids[ref])
    test_hash = ids[test]
    test_group = groups[test]
    matches = high[test_group] >= 0
    other_hash = matches & ((low[test_group] != test_hash) | (high[test_group] != test_hash))
    ref_hashes = np.unique(ids[ref])
    test_hashes = np.unique(test_hash)
    same_hash = np.isin(test_hash, ref_hashes)
    shared_count = len(np.intersect1d(ref_hashes, test_hashes))
    counts = [int(np.count_nonzero(m)) for m in (same_hash, matches, other_hash)]
    assert counts[2] <= counts[1] <= len(test)
    if split_type == "按哈希":
        assert shared_count == counts[0] == 0 and counts[1] == counts[2]
    out = [split_type, reference_name, test_name, len(ref), len(test), len(ref_hashes), len(test_hashes), shared_count]
    for n in counts:
        out.extend([n, round(100*n/len(test), 6)])
    return out


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out, prefix=".table3-") as folder:
        tmp = Path(folder)
        features, ids, names, families, arches, const, replaced = load_windows(args.data, tmp/"audit.f32")
        groups = group_equal_rows(features)
        del features  # close mapped file before TemporaryDirectory removes it on Windows
        print("Windows, distinct vectors, constant features, replaced cells:", len(groups), int(groups.max())+1, const, replaced)
        split, row_dev, row_test = make_splits(ids, names, families)
        group_window_split = split[ids]
        train, val, test = (np.flatnonzero(group_window_split == s) for s in ("train", "validation", "test"))
        dev = np.sort(np.concatenate([train, val]))
        rows = [compare("按行分层", "外层开发池（全部80%窗口）", "外层测试", row_dev, row_test, ids, groups)]
        for ref_name, te_name, ref, te in [
            ("外层开发池（训练和验证合并）", "外层测试", dev, test),
            ("独立训练", "外层测试", train, test),
            ("独立训练", "独立验证", train, val),
            ("独立验证", "外层测试", val, test),
        ]:
            rows.append(compare("按哈希", ref_name, te_name, ref, te, ids, groups))
        header = ["划分类型","参照集","受检集","参照窗口数","受检窗口数（比例分母）","参照样本标识数","受检样本标识数","两集共有标识数",
                  "受检窗口的标识在参照集出现数","同标识窗口占比_pct","受检窗口的向量在参照集匹配数","任意向量匹配占比_pct",
                  "受检窗口在参照集有不同标识的相同向量数","跨标识相同向量占比_pct"]
        audit_file, split_file = "表3_跨集重复.csv", "返修版哈希划分.csv"
        write_csv(tmp/audit_file, header, rows)
        hash_windows = np.bincount(ids, minlength=len(names))
        write_csv(tmp/split_file, ["Hash","架构","MalwareFamily","PCAP窗口数","返修版组别"],
                  ([h, "|".join(sorted(arches[h])), families[h], hash_windows[i], split[i]] for i,h in enumerate(names)))
        for filename in (audit_file, split_file):
            (tmp/filename).replace(args.out/filename)
        print("Unique hashes by group:", dict(Counter(split.tolist())))


if __name__ == "__main__":
    main()
