"""Internal complete-cohort experiments on precomputed multimodal features.
python run_multimodal.py cv --features features.parquet --output results_cv
python run_multimodal.py arm --features features.parquet --output results_arm
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold, train_test_split

MODEL_SEEDS = tuple(range(42, 52))
DRAW_SEEDS = (71, 72, 73)
TARGET_BUDGETS = (24, 239)
GRID = np.round(np.arange(.05, .951, .01), 2)


def csv(frame, output, name):
    frame.to_csv(output / name, encoding="utf-8-sig", index=False)


def forest(seed, jobs):
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=jobs, class_weight="balanced")


def measures(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {"n":len(y),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "macro_f1":f1_score(y,pred,average="macro"),"attack_recall":tp/(tp+fn),
            "benign_recall":tn/(tn+fp),"mcc":matthews_corrcoef(y,pred)}


def evaluate_cv(df, y, groups, out, jobs):
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(df,y))
    folds_out = np.zeros(len(y),dtype=np.int8)
    for fold,(_,idx) in enumerate(folds,start=1):
        folds_out[idx]=fold
    stats, prediction_parts, fn_sets = [], [], {}
    for name,cols in groups.items():
        X=df[cols].to_numpy(dtype=np.float32)
        if name == "STRACE相对频率":
            counts=np.expm1(X.astype(np.float64))
            totals=counts.sum(axis=1,keepdims=True)
            X=np.divide(counts,totals,out=np.zeros_like(counts),where=totals!=0).astype(np.float32)
        scores=np.empty(len(y))
        masked=np.empty(len(y)) if name=="融合" else None
        for fold,(train,test) in enumerate(folds,start=1):
            model=forest(42,jobs).fit(X[train],y[train])
            scores[test]=model.predict_proba(X[test])[:,1]
            if masked is not None:
                # Explicit unavailable-at-inference intervention: replace the STRACE block
                # with training-fold medians, leaving PCAP and SAR untouched.
                ix=[i for i,c in enumerate(cols) if c.startswith("st_")]
                altered=X[test].copy()
                altered[:,ix]=np.median(X[train][:,ix],axis=0)
                masked[test]=model.predict_proba(altered)[:,1]
        def add_results(label,score):
            pred=(score>.5).astype(np.int8)  # sklearn's tie policy for labels [0,1]
            for fold,(_,test) in enumerate(folds,start=1):
                stats.append({"模型":label,"范围":f"fold_{fold}",**measures(y[test],pred[test])})
            stats.append({"模型":label,"范围":"合并折外预测",**measures(y,pred)})
            meta=df[["Hash","Arch","MalwareFamily"]].copy()
            prediction_parts.append(meta.assign(model=label,fold=folds_out,y_true=y,score=score,pred=pred))
            fn_sets[label]=set(df.Hash[y!=pred])
        add_results(name,scores)
        if masked is not None:
            add_results("融合_屏蔽STRACE",masked)
        print(name, "OOF completed",flush=True)
    metrics=pd.DataFrame(stats)
    csv(metrics,out,"逐折及合并指标.csv")
    foldmetrics=metrics.loc[metrics["范围"]!="合并折外预测"]
    sums=foldmetrics.groupby("模型")[["macro_f1","attack_recall","benign_recall"]].agg(["mean","std"])
    sums.columns=["_".join(pair) for pair in sums.columns]
    csv(sums.reset_index(),out,"五折均值及标准差.csv")
    sets=[fn_sets[name] for name in ("PCAP","SAR","STRACE")]
    table=[]
    for i,m in enumerate(("PCAP","SAR","STRACE")):
        table.append([m,len(sets[i])])
    for i,j,m in [(0,1,"PCAP 与 SAR"),(0,2,"PCAP 与 STRACE"),(1,2,"SAR 与 STRACE")]:
        table.append([m,len(sets[i]&sets[j])])
    table.extend([["三者均错判",len(set.intersection(*sets))],["至少一种错判",len(set.union(*sets))],
                  ["融合纠正的 PCAP 错判",len(sets[0]-fn_sets["融合"])],
                  ["融合新增的 PCAP 原正确样本错判",len(fn_sets["融合"]-sets[0])]])
    csv(pd.DataFrame(table,columns=["集合","文件数"]),out,"错判交集.csv")
    pd.concat(prediction_parts,ignore_index=True).to_parquet(out/"逐文件折外预测.parquet",index=False)


def select_threshold(y, score):
    # Class-specific F1 directly from confusion counts. Preset ordering breaks
    # ties by proximity to .50 and then the higher threshold.
    def key(t):
        p=score>t
        tp=int((p & (y==1)).sum()); tn=int((~p & (y==0)).sum())
        wrong=len(y)-tp-tn
        f1=.5*(2*tp/(2*tp+wrong)+2*tn/(2*tn+wrong))
        return (-f1,round(abs(t-.5),5),-t)
    return float(min(GRID,key=key))


def evaluate_arm(df, y, cols, out, jobs):
    X=df[cols].to_numpy(dtype=np.float32)
    source=np.flatnonzero(df.Arch.ne("ARM"))
    target=np.flatnonzero(df.Arch.eq("ARM"))
    assert len(target)==4792
    dev,test=train_test_split(target,test_size=.8,random_state=2042,stratify=y[target])
    assert len(set(dev)&set(test))==0
    roles=np.full(len(df),"source_train",dtype=object)
    roles[dev]="target_development";roles[test]="target_test"
    csv(df[["Hash","Arch","MalwareFamily"]].assign(role=roles),out,"固定队列.csv")
    sampled={}; labelrows=[]
    for draw in DRAW_SEEDS:
        rng=np.random.default_rng(draw)
        pool_by_class=[rng.permutation(np.sort(dev[y[dev]==c])) for c in (0,1)]
        for budget in TARGET_BUDGETS:
            n0=round(budget*len(pool_by_class[0])/len(dev))
            ids=np.r_[pool_by_class[0][:n0],pool_by_class[1][:budget-n0]]
            sampled[draw,budget]=ids
            for i in ids:
                labelrows.append([draw,budget,df.Hash.iat[i],df.MalwareFamily.iat[i],int(y[i])])
    csv(pd.DataFrame(labelrows,columns=["draw_seed","budget","Hash","family","y_true"]),out,"目标标签清单.csv")
    parts=out/"按模型种子";parts.mkdir(exist_ok=True)
    expected=[]
    for seed in MODEL_SEEDS:
        summaryfile=parts/f"metrics_{seed}.csv";probfile=parts/f"predictions_{seed}.parquet"
        expected.append(summaryfile)
        if summaryfile.exists() and probfile.exists():
            print(f"seed {seed} already complete",flush=True);continue
        model=forest(seed,jobs).fit(X[source],y[source])
        s=model.predict_proba(X)[:,1]
        meta=df.iloc[test][["Hash","MalwareFamily"]].reset_index(drop=True).assign(y_true=y[test])
        predcols={}; rows=[]
        def record(name,draw,budget,score,threshold,labels):
            tag=f"{name}_{draw}_{budget}"
            predcols[tag]=score
            pred=(score>threshold).astype(np.int8)
            rows.append({"model_seed":seed,"draw_seed":draw,"budget":budget,"method":name,
                         "threshold":threshold,"score_column":tag,"calibration_benign":int((y[labels]==0).sum()),
                         "calibration_attack":int((y[labels]==1).sum()),**measures(y[test],pred)})
        record("source",-1,0,s[test],.5,np.array([],dtype=int))
        for (draw,budget),ids in sampled.items():
            t=select_threshold(y[ids],s[ids])
            record("calibrated",draw,budget,s[test],t,ids)
            train=np.r_[source,ids]
            adapted=forest(seed,jobs).fit(X[train],y[train])
            score=adapted.predict_proba(X[test])[:,1]
            record("retrained",draw,budget,score,.5,ids)
        pd.concat([meta,pd.DataFrame(predcols)],axis=1).to_parquet(probfile,index=False)
        temp=summaryfile.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temp,index=False,encoding="utf-8-sig")
        temp.replace(summaryfile)
        print(f"ARM seed {seed} complete",flush=True)
    metrics=pd.concat([pd.read_csv(f) for f in expected],ignore_index=True)
    csv(metrics,out,"逐种子逐抽样结果.csv")
    variables=["macro_f1","attack_recall","benign_recall","fp","fn","threshold"]
    agg=metrics.groupby(["method","budget"])[variables].agg(["mean","std"])
    agg.columns=["_".join(keys) for keys in agg.columns]
    cv=agg.reset_index()
    csv(cv,out,"方法预算汇总.csv")
    joints=metrics[metrics["method"]!="source"].pivot(index=["model_seed","draw_seed","budget"],columns="method",values="macro_f1").reset_index()
    base=metrics[metrics.method.eq("source")].set_index("model_seed").macro_f1
    joints["source"]=joints.model_seed.map(base)
    joints["retrained_minus_calibrated"]=joints.retrained-joints.calibrated
    joints["calibrated_minus_source"]=joints.calibrated-joints.source
    csv(joints,out,"同标签预算配对差.csv")
    print(cv[["method","budget","macro_f1_mean","macro_f1_std","fp_mean","fn_mean"]].to_string(index=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("mode",choices=["arm","cv"])
    ap.add_argument("--features",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--jobs",type=int,default=3);args=ap.parse_args()
    df=pd.read_parquet(args.features);df["Arch"]=df.Arch.str.upper()
    df=df.sort_values(["Arch","Hash"],ignore_index=True)
    assert len(df)==17023 and df.Hash.is_unique and not df.MalwareFamily.eq("Unknown").any()
    y=df.MalwareFamily.ne("Benign").to_numpy(np.int8)
    pc=[c for c in df if c.startswith("pc_")];sa=[c for c in df if c.startswith("sa_")]
    st=[c for c in df if c.startswith("st_")]
    assert pc and sa and st
    allcols=[c for c in df if c.startswith(("pc_","st_","sa_"))]
    if not np.isfinite(df[allcols].to_numpy()).all():
        raise ValueError("non-finite feature values")
    args.output.mkdir(exist_ok=True,parents=True)
    cfg={"mode":args.mode,"input_sha256":hashlib.sha256(args.features.read_bytes()).hexdigest(),
         "feat_dimensions":[len(pc),len(st),len(sa)],"feature_order":allcols,
         "forest":{"n_estimators":200,"max_features":"sqrt","class_weight":"balanced","other_settings":"sklearn defaults"},
         "seeds":list(MODEL_SEEDS) if args.mode=="arm" else [42],
         "folds":"sample-level stratified 5-fold shuffled seed=42, binary labels; sorted Arch,Hash" if args.mode=="cv" else None,
         "arm_protocol": {"test_fraction":0.8,"split_seed":2042,"target_development_different_from_test":True,
                          "draw_seeds":list(DRAW_SEEDS),"labeled_budgets":list(TARGET_BUDGETS),"threshold_grid":GRID.tolist(),
                          "threshold_tie":"closest to .5 then higher threshold, attack if score > threshold",
                          "summary":"SD over repeated runs sharing the same target test; not a population CI"} if args.mode=="arm" else None,
         "python":platform.python_version(),"sklearn":sklearn.__version__,
         "program_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    cfg_path=args.output/"协议.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf-8"))!=cfg:
        raise ValueError("configuration changed; choose a fresh output directory")
    cfg_path.write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding="utf-8")
    if args.mode=="arm":
        evaluate_arm(df,y,allcols,args.output,args.jobs)
    else:
        groups={"PCAP":pc,"SAR":sa,"STRACE":st,"PCAP+STRACE":pc+st,"PCAP+SAR":pc+sa,
                "融合":allcols,"STRACE相对频率":st}
        evaluate_cv(df,y,groups,args.output,args.jobs)


if __name__=="__main__":
    main()
