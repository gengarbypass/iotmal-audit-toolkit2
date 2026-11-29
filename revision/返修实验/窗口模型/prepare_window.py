"""Prepare the group-disjoint PCAP window experiment (CPU, Windows/Linux).

python prepare_window.py --dataset "/path/to/CIC-YNU-IoTMal Dataset 2026" \
    --split "/path/to/返修版哈希划分.csv" --out cache

The row order is ARM, MIPS, MIPSEL, x86, then the released Parquet row order.
All arrays retain the original window distribution. Scaling and class balancing
belong to the subsequent training step. Unknown is counted as attack.
"""
import argparse
import csv
import hashlib
import json
import platform
import tarfile
import tempfile
from contextlib import closing
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ARCHES = ("arm", "mips", "mipsel", "x86")
SPLITS = ("train", "validation", "test")
FEATURES = (
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
    "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min",
    "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
)
BATCH = 65536
CACHE_VERSION = 1
META = pa.schema([
    ("Hash", pa.string()), ("Arch", pa.string()), ("MalwareFamily", pa.string()),
    ("y_true", pa.int8()), ("split", pa.string()),
])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as inp:
        for block in iter(lambda: inp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pcap_bytes(root, arch):
    folder = root / arch
    hits = sorted(folder.rglob("pcap.parquet"))
    if len(hits) == 1:
        return hits[0].relative_to(root).as_posix(), hits[0].read_bytes()
    archive = folder / "Parquet Format.tar.xz"
    if hits or not archive.is_file():
        raise ValueError(f"Cannot select one PCAP file for {arch}; found: {hits}")
    with tarfile.open(archive, "r|xz") as tar:
        for member in tar:
            if member.isfile() and PurePosixPath(member.name).name == "pcap.parquet":
                with tar.extractfile(member) as stream:
                    return f"{archive.relative_to(root).as_posix()}!{member.name}", stream.read()
    raise ValueError(f"PCAP missing in {archive}")


def read_split(path):
    with path.open(encoding="utf-8-sig", newline="") as inp:
        rows = list(csv.DictReader(inp))
    ids = [r["Hash"] for r in rows]
    if len(set(ids)) != len(ids) or any(not h for h in ids):
        raise ValueError("Duplicate or empty released identifier in split manifest")
    indices = {name: i for i, name in enumerate(ids)}
    arches = [r["架构"].lower() for r in rows]
    families = [r["MalwareFamily"] for r in rows]
    groups = [r["返修版组别"] for r in rows]
    if set(groups) != set(SPLITS) or set(arches) != set(ARCHES) or not all(families):
        raise ValueError("Incomplete architecture, family, or split in manifest")
    counts = np.array([int(r["PCAP窗口数"]) for r in rows], dtype=np.int64)
    labels = np.array([int(f.strip().lower() != "benign") for f in families], dtype=np.int8)
    return indices, arches, families, groups, counts, labels


def check_cached(out, signature):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_signature"] != signature:
        raise ValueError(f"Existing cache at {out} has different dataset, split or format; choose a new --out")
    for filename, info in manifest["outputs"].items():
        path = out / filename
        if path.stat().st_size != info["bytes"] or sha256(path) != info["sha256"]:
            raise ValueError(f"Existing cache fails integrity check: {path}")
    return manifest


def prepare(root, split_csv, out):
    root = root.resolve()
    out = out.resolve()
    if out == root or root in out.parents:
        raise ValueError("Select a cache directory outside the read-only dataset")
    indices, arches, families, groups, expected, labels = read_split(split_csv)
    sources, payloads = {}, {}
    for arch in ARCHES:
        origin, payload = pcap_bytes(root, arch)
        sources[arch] = {"path": origin, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        payloads[arch] = payload
    signature = {"cache_version": CACHE_VERSION, "split_sha256": sha256(split_csv),
                 "source_sha256": {a: v["sha256"] for a, v in sources.items()}}
    if out.exists():
        return check_cached(out, signature)
    out.parent.mkdir(parents=True, exist_ok=True)
    group_values = np.array([SPLITS.index(s) for s in groups], dtype=np.int8)
    group_dict = pa.array(SPLITS)
    observed = np.zeros_like(expected)
    nrows = int(expected.sum())
    minima = np.full(len(FEATURES), np.inf)
    maxima = np.full(len(FEATURES), -np.inf)
    bad_counts = np.zeros(len(FEATURES), dtype=np.int64)
    require_order = list(FEATURES)
    with tempfile.TemporaryDirectory(prefix=".window-prep-", dir=out.parent) as work_name:
        work = Path(work_name)
        staged = work / "staged"
        staged.mkdir()
        raw = np.memmap(work / "all_features.bin", mode="w+", shape=(nrows, len(FEATURES)), dtype=np.float32)
        cursor = 0
        with pq.ParquetWriter(staged / "meta.parquet", META, compression="zstd") as meta_writer:
            for arch in ARCHES:
                with closing(pq.ParquetFile(pa.BufferReader(payloads.pop(arch)))) as parquet:
                    columns = parquet.schema_arrow.names
                    if [c for c in columns if c not in ("Hash", "Arch", "MalwareFamily")] != require_order:
                        raise ValueError(f"{arch} PCAP numeric schema differs from the expected column order")
                    sources[arch]["rows"] = parquet.metadata.num_rows
                    for batch in parquet.iter_batches(columns=["Hash", "Arch", "MalwareFamily", *FEATURES], batch_size=BATCH):
                        h, a, f = (batch.column(i) for i in range(3))
                        if any(col.null_count for col in (h, a, f)):
                            raise ValueError("Null identifier, family or architecture in PCAP")
                        # Check every distinct (identifier, family, architecture) combination.
                        triples = pa.Table.from_arrays([h, f, a], names=["h","f","a"]).group_by(
                            ["h","f","a"], use_threads=False).aggregate([])
                        for key, family, declared_arch in zip(*(c.to_pylist() for c in triples.columns)):
                            if key not in indices:
                                raise ValueError(f"Unknown identifier in source: {key!r}")
                            k = indices[key]
                            if declared_arch.lower() != arch or arches[k] != arch or families[k] != family:
                                raise ValueError(f"Metadata conflict for {key!r}")
                        encoded = h.dictionary_encode()
                        lookup = np.fromiter((indices[key] for key in encoded.dictionary.to_pylist()), dtype=np.int32)
                        row_ids = lookup[encoded.indices.to_numpy()]
                        observed += np.bincount(row_ids, minlength=len(observed))
                        split_index = group_values[row_ids]
                        train_rows = split_index == SPLITS.index("train")
                        end = cursor + batch.num_rows
                        if end > nrows:
                            raise ValueError("Source contains more rows than split manifest")
                        for j in range(len(FEATURES)):
                            col = batch.column(j+3).to_numpy(zero_copy_only=False)
                            bad = ~np.isfinite(col)
                            bad_counts[j] += np.count_nonzero(bad)
                            if bad.any():
                                col = np.where(bad, 0, col)
                            data = col.astype(np.float32)
                            if not np.isfinite(data).all():
                                raise ValueError(f"float32 overflow in {arch}, {FEATURES[j]}")
                            data[data == 0] = 0.0
                            raw[cursor:end, j] = data
                            if train_rows.any():
                                train_col = data[train_rows]
                                minima[j] = min(minima[j], train_col.min())
                                maxima[j] = max(maxima[j], train_col.max())
                        metadata = pa.Table.from_arrays([h, a, f, pa.array(labels[row_ids]),
                                                        pc.take(group_dict,pa.array(split_index))], schema=META)
                        meta_writer.write_table(metadata)
                        cursor = end
                print(f"Verified {arch}: {sources[arch]['rows']:,} windows", flush=True)
        if cursor != nrows or not np.array_equal(expected, observed):
            raise ValueError("Window counts did not reconcile per released identifier")
        keep = minima != maxima
        if not keep.any() or not np.isfinite(minima).all() or not np.isfinite(maxima).all():
            raise ValueError("Training features empty or non-finite")
        names = [f for f, k in zip(FEATURES, keep) if k]
        dest = np.lib.format.open_memmap(staged / "X.npy", mode="w+", dtype=np.float32, shape=(nrows, len(names)))
        for begin in range(0, nrows, BATCH):
            stop = min(begin+BATCH, nrows)
            dest[begin:stop] = raw[begin:stop, :][:, keep]
        dest.flush()
        del dest, raw
        counts = {}
        for i, group in enumerate(SPLITS):
            pick = group_values == i
            counts[group] = {"ids": int(pick.sum()), "windows": int(expected[pick].sum()),
                             "benign_windows": int(expected[pick & (labels==0)].sum()),
                             "attack_windows": int(expected[pick & (labels==1)].sum())}
        outputs = {name: {"bytes": (staged/name).stat().st_size, "sha256": sha256(staged/name)}
                   for name in ["X.npy", "meta.parquet"]}
        manifest = {"input_signature": signature, "inputs": sources,
                    "architecture_order": list(ARCHES), "row_order": "published Parquet row order within architecture",
                    "feature_names": names, "input_feature_names": list(FEATURES),
                    "constant_selection": "removed only if constant among all training rows in cleaned float32 representation",
                    "removed_constants": {name: float(minima[j]) for j,name in enumerate(FEATURES) if not keep[j]},
                    "nonfinite_to_zero": dict(zip(FEATURES, bad_counts.tolist())),
                    "scaled": False, "balanced": False, "label_mapping": {"Benign": 0, "other (including Unknown)": 1},
                    "shape": [nrows, len(names)], "dtype": "float32", "split_counts": counts,
                    "outputs": outputs, "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                                      "pyarrow": pa.__version__}}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        if out.exists():
            return check_cached(out, signature)
        staged.rename(out)
        return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "cache")
    args = parser.parse_args()
    manifest = prepare(args.dataset, args.split, args.out)
    print("Cache ready:", args.out.resolve(), manifest["shape"], manifest["split_counts"], flush=True)
