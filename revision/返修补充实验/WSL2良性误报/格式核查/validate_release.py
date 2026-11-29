"""Validate the order-to-file adapter against the released x86 benign trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from openpyxl import load_workbook

from adapter import DIRECTORY, WINDOW, encode

ROOT = DIRECTORY.parents[2]


def benign_files(pf, names):
    idx=pf.schema_arrow.get_field_index("MalwareFamily")
    groups=[]
    for g in range(pf.num_row_groups):
        s=pf.metadata.row_group(g).column(idx).statistics
        if s is None or not s.has_min_max or s.min <= "Benign" <= s.max:
            groups.append(g)
    last_key=None; buffered=[]
    for b in pf.iter_batches(row_groups=groups,batch_size=16384,
                             columns=["Hash","MalwareFamily",*names],use_threads=False):
        df=b.to_pandas(use_threads=False)
        df=df[df.MalwareFamily.eq("Benign")]
        if df.empty:
            continue
        ids=df.Hash.to_numpy()
        vals=df[names].fillna(0).to_numpy()
        assert np.all((vals>=0)&(vals<=WINDOW)) and np.array_equal(vals,vals.astype(np.uint8))
        compact=np.asarray(vals,dtype=np.uint8,order="C")
        bounds=np.r_[0,np.flatnonzero(ids[:-1]!=ids[1:])+1,len(ids)]
        for start,end in zip(bounds[:-1],bounds[1:]):
            key=ids[start]
            if last_key is not None and last_key!=key:
                yield last_key,np.concatenate(buffered)
                buffered=[]
            buffered.append(compact[start:end].copy())
            last_key=key
    if buffered:
        yield last_key,np.concatenate(buffered)


def decode(matrix):
    # For rolling category codes z, the observed dot product of a row with
    # 1..D equals sum(z[i-19:i+1]). Subtract adjacent rows and invert at lag 20.
    n,d=matrix.shape
    codes=np.arange(1,d+1,dtype=np.int32)
    s=matrix @ codes
    increments=np.diff(s,prepend=np.int32(0))
    padded=np.pad(increments,(0,(-n)%WINDOW))
    events=np.cumsum(padded.reshape(-1,WINDOW),axis=0,dtype=np.int32).ravel()[:n]
    if np.any((events<0)|(events>d)):
        return None
    entries=np.zeros((d+1,d),dtype=np.int16)
    entries[1:]=np.eye(d,dtype=np.int16)
    expected=entries[events]
    if n>WINDOW:
        expected[WINDOW:]-=entries[events[:-WINDOW]]
    observed=np.diff(matrix.astype(np.int16),axis=0,prepend=np.zeros((1,d),np.int16))
    if not np.array_equal(expected,observed):
        return None
    return events


def run(dataset):
    path=next((dataset/"x86").rglob("strace.parquet"))
    vocab=json.loads((DIRECTORY/"release_x86_vocabulary.json").read_text(encoding="utf8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==vocab["release_sha256"]
    pf=pq.ParquetFile(path)
    readme=dataset/"Supplementary Information"/"description.xlsx"
    definition=load_workbook(readme,read_only=True)["strace"]["A1"].value
    assert "last 20 rows" in definition
    code_zip=dataset/"codebase"/"CIC-YNU-IoTMal-Sandbox-main.zip"
    with ZipFile(code_zip) as archive:
        worker=next(n for n in archive.namelist() if n.endswith("/sandbox-worker/service/analysis.py"))
        worker_bytes=archive.read(worker)
    capture_lines=[(i,s.strip()) for i,s in enumerate(worker_bytes.decode("utf8").splitlines(),1)
                   if "strace -f " in s and "/strace.log" in s]
    assert len(capture_lines)==1
    raw_cols=["Call_"+v for v in vocab["syscalls"]]
    all_metadata=pd.read_parquet(ROOT/"返修实验"/"多模态"/"features.parquet")
    model_cols=[c for c in all_metadata if c.startswith("st_Call_")]
    assert len(model_cols)==181 and len(raw_cols)==132
    frozen_input=all_metadata.loc[all_metadata.Arch.str.upper().eq("X86")&
                                  all_metadata.MalwareFamily.eq("Benign"),["Hash",*model_cols]].set_index("Hash")
    names=np.array(["<not_in_schema>",*vocab["syscalls"]],dtype=object)
    records=[];first=None
    for key,matrix in benign_files(pf,raw_cols):
        n=len(matrix)
        events=decode(matrix)
        record=dict(Hash=key,release_rows=n,reconstructed=int(events is not None),
                    zero_code_rows=None,max_abs_difference=None)
        if events is not None:
            decoded=names[events].tolist()
            enc=encode(decoded,model_cols)
            ref=frozen_input.loc[key].to_numpy(dtype=np.float32)
            delta=float(np.abs(enc-ref).max())
            record.update(zero_code_rows=int((events==0).sum()),max_abs_difference=delta)
            if first is None:
                first={"Hash":key,"first_event_names":decoded[:30],
                       "first_row_sums":matrix[:30].sum(axis=1).tolist(),
                       "first_rows":n,"feature_max_absolute_difference":delta}
        records.append(record)
    verify=pd.DataFrame(records)
    assert verify.Hash.is_unique and set(verify.Hash)==set(frozen_input.index)
    verify.to_csv(DIRECTORY/"release_x86_benign_validation.csv",index=False,encoding="utf-8-sig")
    ok=verify.reconstructed.eq(1)
    result={"release_definition_cell":"Supplementary Information/description.xlsx, strace!A1",
            "release_definition":definition,"dictionary_sha256":hashlib.sha256(readme.read_bytes()).hexdigest(),
            "original_capture":{"file":worker,"line":capture_lines[0][0],
                "source_sha256":hashlib.sha256(worker_bytes).hexdigest(),
                "verified":"Follows child processes (-f), writing one combined trace. Published feature rows have no PID."},
            "strace_schema_file_sha256":vocab["release_sha256"],
            "scope":"all released x86 benign files with STRACE and complete input matrix",
            "files":len(verify),"rows":int(verify.release_rows.sum()),"model_dimensions":len(model_cols),
            "release_x86_dimensions":len(raw_cols),"exactly_reconstructed_files":int(ok.sum()),
            "rows_of_exactly_reconstructed_files":int(verify.loc[ok,"release_rows"].sum()),
            "zero_code_positions_in_reconstructed_files":int(verify.loc[ok,"zero_code_rows"].sum()),
            "bitwise_identical_181_feature_vectors":int(verify.max_abs_difference.eq(0).sum()),
            "max_abs_difference_reconstructed":float(verify.max_abs_difference.max()),
            "example":first,
            "verification":"Every class count in every observed row is checked against the reconstructed lag-20 trajectory. Each reconstructed sequence then passes through encode() and is compared to the independent frozen 181-column training matrix, including structural zeros. This validates release-row ordering, not upstream parsing of raw log text."}
    (DIRECTORY/"release_validation.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print({k:v for k,v in result.items() if isinstance(v,(float,int))},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    run(parser.parse_args().dataset)
