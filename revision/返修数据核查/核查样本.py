"""从发布版 Parquet 建立按架构和原始 Hash 标识的模态清单，只读数据集。

运行：python 核查样本.py "D:/CIC-YNU-IoTMal Dataset 2026"
依赖：Python 3.10+、pyarrow。输出在脚本所在目录，可用 --output 指定。
样本清单覆盖三模态并集；论文表 1 及排除分析以有 PCAP 的哈希为母集。
"""
import argparse
import csv
import hashlib
import io
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq

ARCHES = ("arm", "mips", "mipsel", "x86")
MODALITIES = ("pcap", "sar", "strace")
KEY_COLS = ["Hash", "MalwareFamily", "Arch"]


def inputs(data_root, arch):
    found = set()
    arch_root = data_root / arch
    for path in sorted(arch_root.rglob("*.parquet")):
        if path.stem.lower() not in MODALITIES:
            continue
        name = path.stem.lower()
        if name in found:
            raise ValueError(f"{arch} 有多个 {name} 文件，请核对来源")
        found.add(name)
        yield name, str(path.relative_to(data_root)), path.read_bytes()
    if found != set(MODALITIES):
        archives = list(arch_root.glob("*arquet*.tar.xz"))
        if len(archives) != 1:
            raise ValueError(f"{arch} 无法确定 Parquet 压缩包")
        with tarfile.open(archives[0], "r|xz") as archive:
            for member in archive:
                filename = PurePosixPath(member.name)
                name = filename.stem.lower()
                if not member.isfile() or filename.suffix.lower() != ".parquet" or name not in MODALITIES:
                    continue
                if name in found:
                    raise ValueError(f"{arch} 的 {name} 输入不唯一")
                found.add(name)
                with archive.extractfile(member) as stream:
                    yield name, f"{archives[0].relative_to(data_root)}!{member.name}", stream.read()
    if found != set(MODALITIES):
        raise ValueError(f"{arch} 缺少模态文件：{set(MODALITIES)-found}")


def scan(payload, arch):
    parquet = pq.ParquetFile(io.BytesIO(payload), read_dictionary=KEY_COLS)
    if not set(KEY_COLS).issubset(parquet.schema_arrow.names):
        raise ValueError("输入缺少哈希、家族或架构元数据")
    counts = Counter()
    for batch in parquet.iter_batches(columns=KEY_COLS, batch_size=200_000):
        grouped = pa.Table.from_batches([batch]).group_by(KEY_COLS, use_threads=False)
        for row in grouped.aggregate([([], "count_all")]).to_pylist():
            digest, family, declared = (row[col] for col in KEY_COLS)
            if not isinstance(digest, str) or not digest.strip():
                raise ValueError(f"{arch} 内存在缺失的样本标识：{digest!r}")
            if not isinstance(declared, str) or declared.strip().lower() != arch:
                raise ValueError(f"{arch} 输入内的 Arch 值异常：{declared!r}")
            if not isinstance(family, str) or not family.strip():
                raise ValueError(f"{arch}/{digest} 家族字段为空，需单独核对")
            counts[digest, family.strip()] += row["count_all"]
    if sum(counts.values()) != parquet.metadata.num_rows:
        raise ValueError("分组后的行数与 Parquet 页脚不一致")
    return counts, parquet.metadata.num_rows, len(parquet.schema_arrow.names)


def make_manifest(data):
    records, file_info = {}, []
    for arch in ARCHES:
        for mod, origin, payload in inputs(data, arch):
            counts, nrows, ncols = scan(payload, arch)
            for (digest, family), count in counts.items():
                key = arch, digest
                if key not in records:
                    records[key] = {"family": family, **dict.fromkeys(MODALITIES, 0)}
                row = records[key]
                if row["family"] != family:
                    raise ValueError(f"{arch}/{digest} 出现多个家族标签，请先核对")
                row[mod] += count
            file_info.append([arch.upper(), mod.upper(), origin, len(payload), hashlib.sha256(payload).hexdigest(),
                              nrows, ncols, len({key[0] for key in counts})])
    return records, file_info


def reason(row):
    if row["pcap"] == 0:
        return "无PCAP，未进入PCAP母集"
    missing = [m.upper() for m in ("sar", "strace") if row[m] == 0]
    return "缺" + "和".join(missing) if missing else "三模态齐全"


def aggregate(records):
    manifest, groups = [], defaultdict(Counter)
    windows = defaultdict(list)
    for (arch, digest), rec in sorted(records.items()):
        fam = rec["family"]
        present, complete = bool(rec["pcap"]), all(rec[m] > 0 for m in MODALITIES)
        why = reason(rec)
        sha_format = bool(re.fullmatch(r"[0-9a-fA-F]{64}", digest))
        manifest.append([arch.upper(), digest, fam, rec["pcap"], rec["sar"], rec["strace"],
                         int(present), int(complete), why, int(sha_format)])
        for k in [(arch.upper(), fam), (arch.upper(), "合计"), ("全部", fam), ("全部", "合计")]:
            g = groups[k]
            g["union"] += 1
            g["pcap_n"] += int(present)
            g["pcap_rows"] += rec["pcap"]
            g["sar_n"] += int(rec["sar"] > 0)
            g["strace_n"] += int(rec["strace"] > 0)
            g["complete"] += int(complete)
            g["excluded"] += int(present and not complete)
            g[why] += 1
            if present:
                windows[k, complete].append(rec["pcap"])
    return manifest, groups, windows


COUNTS = ["union", "pcap_n", "pcap_rows", "sar_n", "strace_n", "complete", "excluded",
          "缺SAR", "缺STRACE", "缺SAR和STRACE", "无PCAP，未进入PCAP母集"]


def write_csv(path, headings, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(headings)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    records, sources = make_manifest(args.dataset.resolve())
    manifest, groups, windows = aggregate(records)
    ranks = {arch.upper(): i for i, arch in enumerate(ARCHES)}
    sorted_groups = sorted(groups, key=lambda k:(ranks.get(k[0],4), k[1] != "合计", k[1]))
    cross_arch = len(records) - len({digest for _, digest in records})
    totals = groups["全部", "合计"]
    for counts in groups.values():
        assert counts["pcap_n"] == counts["complete"] + counts["excluded"]
        assert counts["excluded"] == sum(counts[x] for x in ["缺SAR", "缺STRACE", "缺SAR和STRACE"])
        assert counts["union"] == counts["pcap_n"] + counts["无PCAP，未进入PCAP母集"]
    assert len(sources) == len(ARCHES) * len(MODALITIES)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"逐哈希样本清单.csv",
              ["架构","原始Hash标识","家族","PCAP窗口数","SAR行数","STRACE行数","进入PCAP母集_1是","三模态齐全_1是","纳入或排除依据","符合64位十六进制格式_1是"],manifest)
    write_csv(out/"表1_样本流向与家族统计.csv",
              ["架构","家族","任一模态标识数","PCAP标识数","PCAP窗口数","SAR标识数","STRACE标识数","三模态齐全",
               "PCAP中未纳入","仅缺SAR","仅缺STRACE","同时缺SAR和STRACE","无PCAP有其他模态",
               "纳入者每标识窗口中位数","排除者每标识窗口中位数"],
              [[*k, *[groups[k][col] for col in COUNTS],
                *[median(windows[k, kept]) if windows[k, kept] else "" for kept in (True, False)]]
               for k in sorted_groups])
    write_csv(out/"输入文件校验.csv",
              ["架构","模态","来源_相对数据集路径","Parquet字节数","Parquet内容SHA256","原始行数","列数","不同样本标识数"],
              sorted(sources))
    print("All:", {c:totals[c] for c in COUNTS}, "cross-arch repeated hash entries:", cross_arch)
    print("Unknown:", {c:groups["全部","Unknown"][c] for c in COUNTS})
    for arch in ARCHES:
        g=groups[arch.upper(),"合计"]
        print(arch, [g[c] for c in COUNTS])
    print("pyarrow",pa.__version__)


if __name__ == "__main__":
    main()
