"""Build per-file PCAP, STRACE and SAR features on CPU.

Usage: python prepare_multimodal.py --dataset "/path/to/dataset" --samples "/path/to/逐哈希样本清单.csv"
Source feature definitions:
https://github.com/gengarbypass/iotmal-audit-toolkit2/blob/ac4eb87a2a501c1ddccdf4fcd398e2109b81c97a/toolkit/multimodal_sample_level.py
"""
import argparse
import hashlib
import io
import json
import os
import platform
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ARCHES = ("arm", "mips", "mipsel", "x86")
SAR_COLS = (
    "cpu-load[0].usr", "cpu-load[0].sys", "cpu-load[0].idle",
    "process-and-context-switch.proc", "process-and-context-switch.cswch",
    "paging.fault", "paging.majflt", "io.tps", "io.io-writes.wtps",
    "memory.memused-percent", "memory.dirty", "memory.anonpg", "kernel.file-nr", "kernel.inode-nr",
    "queue.runq-sz", "queue.plist-sz", "queue.ldavg-1", "network.net-sock.totsck",
    "network.net-sock.tcpsck", "network.net-sock.udpsck", "network.net-sock.rawsck",
    "network.net-tcp.active", "network.net-tcp.passive", "network.net-tcp.iseg",
    "network.net-tcp.oseg", "network.net-etcp.retrseg", "network.net-etcp.orsts",
    "network.net-udp.idgm", "network.net-udp.odgm", "network.net-icmp.omsg",
    "network.net-dev[1].rxpck", "network.net-dev[1].txpck", "network.net-dev[1].rxkB",
    "network.net-dev[1].txkB", "disk[0].tps", "disk[0].wr_sec",
)
META = ["Hash", "Arch", "MalwareFamily"]
SOURCE_COMMIT = "ac4eb87a2a501c1ddccdf4fcd398e2109b81c97a"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for block in iter(lambda: inp.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load_sources(root, arch):
    folder = root / arch
    sources = {}
    names = {"pcap", "sar", "strace"}
    for name in names:
        hits = list(folder.rglob(name+".parquet"))
        if len(hits) > 1:
            raise ValueError(f"Ambiguous {arch}/{name} source")
        if hits:
            sources[name] = (hits[0].relative_to(root).as_posix(), hits[0].read_bytes())
    if sources.keys() != names:
        archive = folder / "Parquet Format.tar.xz"
        with tarfile.open(archive, "r|xz") as tar:
            for member in tar:
                p = PurePosixPath(member.name)
                if member.isfile() and p.suffix == ".parquet" and p.stem in names:
                    if p.stem in sources:
                        raise ValueError(f"Multiple sources for {arch}/{p.stem}")
                    with tar.extractfile(member) as stream:
                        sources[p.stem] = (f"{archive.relative_to(root).as_posix()}!{member.name}", stream.read())
    if sources.keys() != names:
        raise ValueError(f"Incomplete input folder: {arch}")
    return sources


def pcap_features(pqfile):
    df = pqfile.read(use_threads=False).to_pandas(use_threads=False)
    cols = [c for c in df if c not in META]
    grp = df.groupby("Hash", sort=True)
    x = pd.concat([grp[cols].mean().add_prefix("pc_m_"), grp[cols].std(ddof=1).fillna(0).add_prefix("pc_s_"),
                   grp.size().rename("pc_n_windows")], axis=1)
    families = grp["MalwareFamily"].first()
    if not grp["MalwareFamily"].nunique(dropna=False).eq(1).all():
        raise ValueError("Inconsistent family within a PCAP identifier")
    return x, families, grp.size()


def sar_features(pqfile):
    cols = [c for c in SAR_COLS if c in pqfile.schema_arrow.names]
    if not cols:
        raise ValueError("No prespecified SAR counters are present")
    df = pqfile.read(columns=["Hash", *cols], use_threads=False).to_pandas(use_threads=False)
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    grp = df.groupby("Hash", sort=True)
    x = pd.concat([grp[cols].mean().add_prefix("sa_m_"), grp[cols].max().add_prefix("sa_x_")],
                  axis=1).astype("float32")
    return x, grp.size()


def strace_features(pqfile, expected):
    cols = [c for c in pqfile.schema_arrow.names if c.startswith("Call_")]
    ids = list(expected.index)
    id_map = {h: i for i, h in enumerate(ids)}
    sums = np.zeros((len(ids), len(cols)), dtype=np.float64)
    counts = np.zeros(len(ids), dtype=np.int64)
    # Skip columns whose encoded finite extrema are both zero in this row group.
    # Missing syscall observations also contribute zero in the published aggregation.
    schema_idx = {k: pqfile.schema_arrow.get_field_index(k) for k in cols}
    for r in range(pqfile.num_row_groups):
        g = pqfile.metadata.row_group(r)
        active = []
        for j, col in enumerate(cols):
            s = g.column(schema_idx[col]).statistics
            if not (s and s.has_min_max and s.min == 0 and s.max == 0):
                active.append((j,col))
        selected = ["Hash", *[c for _,c in active]]
        for b in pqfile.iter_batches(batch_size=65536, row_groups=[r], columns=selected, use_threads=False):
            if b.column(0).null_count:
                raise ValueError("Missing STRACE identifier")
            encoded = b.column(0).dictionary_encode()
            codes = encoded.indices.to_numpy()
            starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
            lookup = np.array([id_map[h] for h in encoded.dictionary.to_pylist()], dtype=np.int32)
            row_ids = lookup[codes[starts]]
            lengths = np.diff(np.r_[starts, b.num_rows])
            np.add.at(counts, row_ids, lengths)
            for i,(j,c) in enumerate(active):
                col = b.column(i+1)
                values = col.to_numpy(zero_copy_only=False)
                if not np.issubdtype(values.dtype, np.number):
                    values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=np.float32)
                if np.issubdtype(values.dtype, np.floating):
                    values = values.astype(np.float32, copy=False)
                    if np.isnan(values).any():
                        values = np.where(np.isnan(values), 0, values)
                totals = np.add.reduceat(values, starts, dtype=np.float64)
                np.add.at(sums[:,j], row_ids, totals)
    if not np.array_equal(counts, expected.to_numpy()):
        raise ValueError("STRACE event counts differ from the sample inventory")
    if not np.isfinite(sums).all() or (sums<0).any():
        raise ValueError("Negative or non-finite syscall totals")
    features = np.log1p(sums.astype(np.float32))
    return pd.DataFrame(features,index=pd.Index(ids,name="Hash"),columns=["st_"+c for c in cols]), float(sums.max())


def confirm_counts(observed, expected):
    expected = expected[expected > 0]
    if not observed.sort_index().equals(expected.sort_index().rename(observed.name)):
        if observed.to_dict() != expected.to_dict():
            raise ValueError("Per-identifier input row count differs from the sample inventory")


def build(dataset, inventory, out_dir):
    if out_dir.resolve() == dataset.resolve() or dataset.resolve() in out_dir.resolve().parents:
        raise ValueError("Output must be outside the source dataset")
    registry = pd.read_csv(inventory, encoding="utf-8-sig", dtype={"原始Hash标识":str})
    if registry["原始Hash标识"].duplicated().any():
        raise ValueError("Sample identifiers repeat globally")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, inputs, arch_stats = [], {}, {}
    for arch in ARCHES:
        print(f"Reading {arch}...",flush=True)
        ref = registry.loc[registry["架构"].str.lower()==arch].set_index("原始Hash标识")
        sources = load_sources(dataset, arch)
        inputs[arch] = {}
        for name, (location, payload) in sources.items():
            inputs[arch][name] = {"location":location,"sha256":hashlib.sha256(payload).hexdigest(),"bytes":len(payload)}
        def parquet(name):
            return pq.ParquetFile(io.BytesIO(sources[name][1]))
        pc, families, pc_counts = pcap_features(parquet("pcap"))
        confirm_counts(pc_counts, ref["PCAP窗口数"])
        if families.to_dict() != ref.loc[ref["PCAP窗口数"]>0,"家族"].to_dict():
            raise ValueError(f"PCAP family mismatch: {arch}")
        sa, sa_counts = sar_features(parquet("sar"))
        confirm_counts(sa_counts, ref["SAR行数"])
        st, max_total = strace_features(parquet("strace"), ref.loc[ref["STRACE行数"]>0, "STRACE行数"])
        features = pc.join([st, sa], how="inner").sort_index()
        approved = ref.index[ref["三模态齐全_1是"] == 1]
        if set(features.index) != set(approved) or features.index.has_duplicates:
            raise ValueError(f"Three-modality join differs from the audited sample inventory: {arch}")
        features.insert(0, "MalwareFamily", families.reindex(features.index))
        features.insert(0,"Arch",arch.upper())
        frames.append(features)
        arch_stats[arch] = {"ids":len(features),"pcap_dims":len(pc.columns),"sar_dims":len(sa.columns),
                            "strace_dims":len(st.columns),"max_raw_call_total": max_total}
        print(f"  verified {len(features):,} complete identifiers; {arch_stats[arch]}",flush=True)
    joined = pd.concat(frames, axis=0, sort=False).reset_index()
    cols = [c for c in joined if c not in META]
    matrix = joined[cols].replace([np.inf,-np.inf],np.nan).fillna(0).astype(np.float32)
    output = pd.concat([joined[META],matrix],axis=1)
    if output["Hash"].duplicated().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Final matrix is not unique and finite")
    with tempfile.TemporaryDirectory(prefix=".multimodal-prepare-",dir=out_dir) as td:
        temp=Path(td)
        output.to_parquet(temp/"features.parquet", index=False, engine="pyarrow",compression="zstd")
        info = {"script_version":1,"source_commit":SOURCE_COMMIT,"inputs":inputs,
                "inventory_sha256":digest(inventory),"matrix_sha256":digest(temp/"features.parquet"),
                "architecture_order":list(ARCHES),"features":cols,"rows":len(output),
                "dims":{key:sum(c.startswith(key+"_") for c in cols) for key in ("pc","st","sa")},
                "architectures":arch_stats,"sar_requested":list(SAR_COLS),
                "feature_order":"PCAP, STRACE, SAR within each architecture; architecture tables concatenated with newly encountered columns appended in source order.",
                "features_definition":{"pc":"All 39 numeric columns: group mean and sample std (ddof=1, missing std -> 0), plus original window count.",
                "sa":"Up to 36 prelisted counters available per architecture: coerce to numeric, group mean and max, float32.",
                "st":"All Call_* fields per architecture. Missing observations contribute zero. Accumulate per-Hash event values in float64; float32 cast then log1p.",
                "missing":"Align union of feature names. Replace remaining NaN and infinities, including structural absence across architectures, with zero before model use."},
                "versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"pyarrow":pa.__version__}}
        (temp/"manifest.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        os.replace(temp/"features.parquet",out_dir/"features.parquet")
        os.replace(temp/"manifest.json",out_dir/"manifest.json")
    print(f"Complete: {len(output)} records, {len(cols)} features, {info['dims']}",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True,type=Path)
    ap.add_argument("--samples",required=True,type=Path)
    ap.add_argument("--out-dir",type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args()
    pa.set_cpu_count(2)
    build(args.dataset,args.samples,args.out_dir)
