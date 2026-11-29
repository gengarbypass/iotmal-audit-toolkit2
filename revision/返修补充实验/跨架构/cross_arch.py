"""Cross-architecture re-evaluation on the revision complete-modality cohort.

From the project root: python "返修补充实验/跨架构/cross_arch.py" --jobs 3
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split


PERCENT = (0.5, 1, 2, 5, 10)
ARCH = ("ARM", "MIPS", "MIPSEL", "X86")
MODELS = ("Fusion", "PCAP", "STRACE", "SAR", "PCAP+SAR", "PCAP+STRACE")
SEEDS = tuple(range(42, 52))
DRAWS = (71, 72, 73)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(frame,path):
    frame.to_csv(path,encoding="utf-8-sig",index=False)


def make_protocol(df, y, arch):
    source=np.flatnonzero(df.Arch.ne(arch))
    target=np.flatnonzero(df.Arch.eq(arch))
    dev,test=train_test_split(target,test_size=.8,random_state=2042,stratify=y[target])
    nvals=[24,48,96,239,479] if arch=="ARM" else [int(np.floor(len(target)*p/100+.5)) for p in PERCENT]
    role=np.full(len(df),"source_train",dtype=object)
    role[dev]="target_development"
    role[test]="target_test"
    roles=df[["Hash","Arch","MalwareFamily"]].assign(role=role)
    sampled={}
    rows=[]
    for draw in DRAWS:
        rng=np.random.default_rng(draw)
        pools=[rng.permutation(np.sort(dev[y[dev]==c])) for c in (0,1)]
        for pct,n in zip(PERCENT,nvals):
            n0=round(n*len(pools[0])/len(dev))
            sel=np.r_[pools[0][:n0],pools[1][:n-n0]]
            assert len(sel)==len(np.unique(sel))==n and len(np.intersect1d(sel,test))==0
            sampled[draw,pct]=sel
            for k in sel: rows.append((draw,n,pct,df.Hash.iat[k],df.MalwareFamily.iat[k],int(y[k])))
    return source,dev,test,roles,sampled,pd.DataFrame(rows,columns=["draw_seed","budget","pct","Hash","family","y_true"])


def design(arch,modality):
    if modality=="Fusion": return (0.0,*PERCENT)
    if arch=="ARM": return (0.0,0.5,5.0)
    return (0.0,) if modality=="PCAP" else ()


def tag(draw,n):
    return "source_-1_0" if n==0 else f"retrained_{draw}_{n}"


def columns(df):
    pc=[c for c in df if c.startswith("pc_")]
    st=[c for c in df if c.startswith("st_")]
    sa=[c for c in df if c.startswith("sa_")]
    return {"Fusion":[c for c in df if c.startswith(("pc_","st_","sa_"))],
            "PCAP":pc,"STRACE":st,"SAR":sa,"PCAP+SAR":pc+sa,"PCAP+STRACE":pc+st}


def run(args):
    helper=args.helper.resolve()
    sys.path.insert(0,str(helper.parent))
    from run_multimodal import forest,measures
    if Path(sys.modules["run_multimodal"].__file__).resolve()!=helper:
        raise ValueError("Unexpected RF helper location")
    old=json.loads((args.arm/"协议.json").read_text(encoding="utf-8"))
    checksum=digest(args.features)
    df=pd.read_parquet(args.features)
    df["Arch"]=df.Arch.str.upper()
    df=df.sort_values(["Arch","Hash"],ignore_index=True)
    if len(df)!=17023 or not df.Hash.is_unique or df.MalwareFamily.eq("Unknown").any():
        raise ValueError("Unexpected complete-case cohort")
    y=df.MalwareFamily.ne("Benign").to_numpy(np.int8)
    feats=columns(df)
    if old["input_sha256"]!=checksum or old["feature_order"]!=feats["Fusion"] or old["seeds"]!=list(SEEDS):
        raise ValueError("Source does not match earlier ARM evaluation")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    proto={"schema":1,"features_sha256":checksum,"ref_arm_protocol_sha256":digest(args.arm/"协议.json"),
           "rf_helper_sha256":digest(helper),"rf":"200 trees, class_weight=balanced, sklearn remaining defaults",
           "cohort":"17,023 complete-case identifiers; Unknown absent. Sorted by Arch then Hash.",
           "test":"80% target stratified by binary class, seed 2042; one locked test per held-out architecture; all remaining architectures enter source training.",
           "source_only":"Threshold 0.5, attack when score > threshold, one measurement per model seed without target labels.",
           "positive_budget":"Retrain with all source IDs plus a stratified nested label subset of a target-development pool; draw seeds 71,72,73.",
           "budget":"Nominal percentage of entire complete-case target-architecture cohort. ARM uses prior counts (24,48,96,239,479). Other architectures use nearest integer, half up.",
           "fold_membership":"Source, target development and target test identities are disjoint per LOAO evaluation.",
           "models":feats, "seeds":SEEDS,"draw_seeds":DRAWS,"sklearn":sklearn.__version__,
           "numpy":np.__version__,"pandas":pd.__version__,"python":platform.python_version(),
           "prediction_scores":"Positive-class probability. Per-identifier metadata and score-column name identify each archived prediction.",
           "table11_reference_seed":42,"summary":"Sample SD across 10 model seeds at zero, across 30 model/label-draw combinations at positive budgets. Same test set; not a population CI."}
    proto=json.loads(json.dumps(proto))
    p=out/"protocol.json"
    if p.exists() and json.loads(p.read_text(encoding="utf-8"))!=proto: raise ValueError("Changed protocol; use a new output")
    p.write_text(json.dumps(proto,ensure_ascii=False,indent=2),encoding="utf-8")
    oldscore=pd.read_csv(args.arm/"逐种子逐抽样结果.csv")
    metric_rows=[]
    family_rows=[]
    split_rows=[]
    label_rows=[]
    for arch in ARCH:
        source,dev,test,roles,sampled,labels=make_protocol(df,y,arch)
        split_rows.append(roles.assign(held_out=arch)); label_rows.append(labels.assign(held_out=arch))
        if arch=="ARM":
            pd.testing.assert_frame_equal(pd.read_csv(args.arm/"固定队列.csv"),roles)
            pd.testing.assert_frame_equal(pd.read_csv(args.arm/"目标标签清单.csv"),labels.drop(columns="pct"),check_dtype=False)
        label_lookup=labels[["pct","budget"]].drop_duplicates().set_index("pct").budget.to_dict()
        print(f"{arch}: {len(source)} source, {len(dev)} development, {len(test)} test; {label_lookup}",flush=True)
        subpred=df.iloc[test][["Hash","Arch","MalwareFamily"]].reset_index(drop=True).assign(y_true=y[test])
        for modal,cols in feats.items():
            pcts=design(arch,modal)
            if not pcts: continue
            X=df[cols].to_numpy(dtype=np.float32)
            jobs=[(-1,0.0,0,source)]
            for draw in DRAWS:
                for pct in pcts:
                    if pct: jobs.append((draw,pct,label_lookup[pct],np.r_[source,sampled[draw,pct]]))
            scoresdir=out/"predictions"/arch/modal
            scoresdir.mkdir(parents=True,exist_ok=True)
            for seed in SEEDS:
                path=scoresdir/f"seed_{seed}.parquet"
                same_arm=(modal=="Fusion" and arch=="ARM")
                if path.exists():pred=pd.read_parquet(path)
                else:
                    if same_arm:
                        earlier=pd.read_parquet(args.arm/"按模型种子"/f"predictions_{seed}.parquet")
                        pd.testing.assert_frame_equal(earlier[subpred.columns.drop("Arch")],subpred.drop(columns="Arch"),check_dtype=False)
                        det={tag(draw,n):earlier[tag(draw,n)].to_numpy() for draw,_,n,_ in jobs}
                    else:
                        det={}
                        for draw,_,n,train in jobs:
                            model=forest(seed,args.jobs).fit(X[train],y[train])
                            det[tag(draw,n)]=model.predict_proba(X[test])[:,1]
                    pred=pd.concat([subpred,pd.DataFrame(det)],axis=1)
                    temp=path.with_suffix(".partial")
                    pred.to_parquet(temp,compression="zstd",index=False);os.replace(temp,path)
                pd.testing.assert_frame_equal(pred[subpred.columns],subpred,check_dtype=False)
                for draw,pct,n,_ in jobs:
                    sc=pred[tag(draw,n)].to_numpy()
                    if not np.isfinite(sc).all() or (sc<0).any() or (sc>1).any():raise ValueError("Score outside unit interval")
                    yes=(sc>.5).astype(np.int8)
                    stats=measures(y[test],yes)
                    if same_arm:
                        prev=oldscore.loc[(oldscore.model_seed==seed)&(oldscore.draw_seed==draw)&
                              (oldscore.budget==n)& oldscore.method.eq("source" if n==0 else "retrained")]
                        assert len(prev)==1 and np.allclose([stats[k] for k in stats],prev[list(stats)].values[0],atol=1e-12,rtol=1e-12)
                        if n==0:
                            for fam,g in pred.groupby("MalwareFamily"):
                                truth=g.y_true.to_numpy()
                                errs=(yes[g.index]!=truth).sum()
                                family_rows.append([seed,fam,len(g),int(errs),"false_alarm" if fam=="Benign" else "missed"])
                    metric_rows.append(dict(held_out=arch,modality=modal,dims=len(cols),model_seed=seed,
                        draw_seed=draw,pct=pct,labeled=n,source_train_n=len(source),target_development_n=len(dev),
                        score_column=tag(draw,n),**stats))
                print(f"{arch} {modal} {seed} checked",flush=True)
    write_csv(pd.concat(split_rows,ignore_index=True),out/"split_by_target.csv")
    write_csv(pd.concat(label_rows,ignore_index=True),out/"target_labels_by_draw.csv")
    write_csv(pd.DataFrame(metric_rows),out/"run_metrics.csv")
    write_csv(pd.DataFrame(family_rows,columns=["model_seed","family","test_n","errors","error_type"]),out/"arm_family_by_seed.csv")


def main():
    here=Path(__file__).resolve().parent
    prev=here.parents[1]/"返修实验"/"多模态"
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features",type=Path,default=prev/"features.parquet")
    ap.add_argument("--arm",type=Path,default=prev/"ARM全预算结果")
    ap.add_argument("--helper",type=Path,default=prev/"run_multimodal.py")
    ap.add_argument("--output",type=Path,default=here/"results")
    ap.add_argument("--jobs",type=int,default=3)
    run(ap.parse_args())


if __name__=="__main__": main()
