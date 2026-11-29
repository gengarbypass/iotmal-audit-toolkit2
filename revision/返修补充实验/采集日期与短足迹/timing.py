"""Read published SAR timestamps and selected STRACE call columns from all four architectures."""
import argparse
import io
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=ROOT/"返修实验"
SAMPLE=ROOT/"返修数据核查"/"逐哈希样本清单.csv"
LOADER=PREV/"多模态"/"prepare_multimodal.py"
CALLS=["Call_connect","Call_socket","Call_exit","Call_exit_group","Call_execve"]


def write(x,name):
    x.to_csv(HERE/name,index=False,encoding="utf-8-sig")


def main(dataset):
    loaders=runpy.run_path(str(LOADER))
    parts=[]; eventparts=[]; schemata={}
    for arch in loaders["ARCHES"]:
        sources=loaders["load_sources"](dataset,arch)
        sar=pq.ParquetFile(io.BytesIO(sources["sar"][1]))
        d=sar.read(columns=["Hash","timestamp","interval"],use_threads=False).to_pandas()
        d["when"]=pd.to_datetime(d.timestamp,format="mixed",errors="coerce")
        d["day"]=d.when.dt.strftime("%Y-%m-%d")
        grp=d.groupby("Hash")
        out=grp.agg(first=("when","min"),last=("when","max"),sar_records=("Hash","size"),
                    valid_time_records=("when","count"),unique_times=("when","nunique"),
                    reported_intervals_sum=("interval","sum"))
        days=d[["Hash","day"]].dropna().drop_duplicates().sort_values(["Hash","day"])
        out["observed_days"]=days.groupby("Hash").day.agg("|".join)
        out["span_seconds"]=(out["last"]-out["first"]).dt.total_seconds()
        parts.append(out.assign(Arch=arch.upper()).reset_index())
        st=pq.ParquetFile(io.BytesIO(sources["strace"][1]))
        available=[c for c in st.schema_arrow.names if c.startswith("Call_")]
        schemata[arch.upper()]=available
        select=[c for c in CALLS if c in available]
        sums=[]
        for batch in st.iter_batches(batch_size=262144,columns=["Hash",*select],use_threads=False):
            b=batch.to_pandas()
            totals=b.groupby("Hash")[select].sum()
            totals["strace_records"]=b.Hash.value_counts()
            sums.append(totals)
        events=pd.concat(sums).groupby(level=0).sum().reindex(columns=[*CALLS,"strace_records"])
        eventparts.append(events.reset_index())
        print(arch,len(out),len(events),flush=True)
    inv=pd.read_csv(SAMPLE).rename(columns={"原始Hash标识":"Hash","架构":"release_arch","家族":"family"})
    ids=inv[["Hash","release_arch","family","三模态齐全_1是","SAR行数","STRACE行数"]].copy()
    ids["release_arch"]=ids.release_arch.str.upper()
    ids=ids.merge(pd.concat(parts,ignore_index=True),on="Hash",how="left",validate="one_to_one")
    ids=ids.merge(pd.concat(eventparts,ignore_index=True),on="Hash",how="left",validate="one_to_one")
    assert (ids.sar_records.fillna(0)==ids["SAR行数"]).all() and (ids.strace_records.fillna(0)==ids["STRACE行数"]).all()
    ids.to_parquet(HERE/"时间与调用逐标识.parquet",index=False)
    (HERE/"各架构调用列.json").write_text(json.dumps(schemata,indent=2),encoding="utf8")
    eff=pd.read_csv(PREV.parent/"返修补充实验"/"分类器与域偏移"/"结果"/"逐调用相对频率效应.csv")
    for arch,cols in schemata.items():
        eff[arch+"_field_in_schema"]=eff.feature.str.removeprefix("st_").isin(cols)
    write(eff,"相对频率效应与原始列覆盖.csv")
    paired=pd.read_parquet(PREV/"短足迹配对"/"results"/"paired_test_predictions.parquet")
    pairs=paired.merge(ids[["Hash","span_seconds","observed_days","sar_records","strace_records",*CALLS]],on="Hash",how="left",validate="one_to_one")
    pairs=pairs[pairs.windows.between(11,30)].copy()
    pairs["outcome"]=np.select([pairs.y_true.eq(0),pairs.pred_q30.eq(0)],["benign","missed_attack"],default="detected_attack")
    pairs.to_parquet(HERE/"短足迹逐文件.parquet",index=False)
    agg=[]
    for scope,d in [("all_short",pairs),("original_matched_triplets",pairs[pairs.matched_triplet.notna()])]:
        for name,g in d.groupby("outcome"):
            for col in ["span_seconds","sar_records","strace_records",*CALLS]:
                x=g[col].dropna()
                rec=dict(scope=scope,outcome=name,field=col,n_files=len(g),n_observed=len(x),n_positive=int(x.gt(0).sum()))
                for q in (.25,.5,.75):
                    rec[f"q{int(q*100):02d}"]=x.quantile(q) if len(x) else np.nan
                agg.append(rec)
    write(pd.DataFrame(agg),"短足迹观测时长与调用.csv")
    complete=ids[ids["三模态齐全_1是"].eq(1)].copy()
    complete["label"]=np.where(complete.family.eq("Benign"),"benign","attack")
    write(complete.groupby(["release_arch","observed_days","label"],dropna=False).size().rename("n").reset_index(),
          "完整队列日期构成.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    main(parser.parse_args().dataset)
