"""Day-disjoint ARM sensitivity, using the first observed single day within each class and its complement."""
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"返修实验"/"多模态"
ORIGINAL=runpy.run_path(str(BASE/"run_multimodal.py"))


def write(df,name):
    df.to_csv(HERE/name,index=False,encoding="utf-8-sig")


def main():
    meta=pd.read_parquet(HERE/"时间与调用逐标识.parquet").set_index("Hash")
    df=pd.read_parquet(BASE/"features.parquet").sort_values(["Arch","Hash"],ignore_index=True)
    cols=df.filter(regex="^(pc_|sa_|st_)").columns
    X=df[cols].to_numpy(dtype=np.float32)
    y=df.MalwareFamily.ne("Benign").to_numpy(dtype=int)
    df["days"]=df.Hash.map(meta.observed_days)
    df["first_year"]=pd.to_datetime(df.Hash.map(meta["first"])).dt.year
    df["last_year"]=pd.to_datetime(df.Hash.map(meta["last"])).dt.year
    assert df.days.notna().all() and df.first_year.eq(df.last_year).all()
    df["class"]=np.where(y,"attack","benign")
    write(df.groupby(["Arch","first_year","class"]).size().rename("n").reset_index(),"记录年份与标签.csv")
    annual=df[["first_year"]].to_numpy()
    proxy=df[["Hash","Arch","class","first_year"]].copy()
    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(annual,y),1):
        stump=DecisionTreeClassifier(max_depth=1,random_state=42).fit(annual[tr],y[tr])
        proxy.loc[te,"fold"]=fold
        proxy.loc[te,"calendar_only_pred"]=stump.predict(annual[te])
    proxy.to_parquet(HERE/"仅年份诊断折外预测.parquet",index=False)
    write(pd.DataFrame([ORIGINAL["measures"](y,proxy.calendar_only_pred)]),"仅年份诊断结果.csv")
    src=np.flatnonzero(df.Arch.ne("ARM"))
    arm=df.Arch.eq("ARM")
    one_day=~df.days.str.contains("|",regex=False)
    eligible=arm & one_day
    early=np.zeros(len(y),bool)
    for klass in (0,1):
        mask=eligible & (y==klass)
        early |= mask & df.days.eq(df.loc[mask,"days"].min())
    late=eligible & ~early
    source_dates={dt for days in df.days.iloc[src] for dt in days.split("|")}
    assert source_dates.isdisjoint(set(df.days[eligible]))
    targets={"early_to_rest":(np.flatnonzero(early),np.flatnonzero(late)),
             "rest_to_early":(np.flatnonzero(late),np.flatnonzero(early))}
    splits=[]; labels=[]; records=[]
    for direction,(dev,test) in targets.items():
        assert set(df.days.iloc[dev]).isdisjoint(df.days.iloc[test])
        role=np.full(len(y),"excluded_cross_midnight",dtype=object)
        role[src]="source"; role[dev]="ARM_dev"; role[test]="ARM_test"
        splits.append(df[["Hash","Arch","MalwareFamily","days"]].assign(direction=direction,role=role))
        selections={}
        for draw in (71,72,73):
            rng=np.random.default_rng(draw)
            pools=[rng.permutation(np.sort(dev[y[dev]==k])) for k in (0,1)]
            for budget,nbenign in [(24,10),(239,97)]:
                selected=np.r_[pools[0][:nbenign],pools[1][:budget-nbenign]]
                assert len(selected)==budget
                selections[draw,budget]=selected
                labels.append(df.iloc[selected][["Hash","class","days"]].assign(direction=direction,draw=draw,budget=budget))
        for seed in range(42,52):
            source=ORIGINAL["forest"](seed,2).fit(X[src],y[src])
            s=source.predict_proba(X)[:,1]
            detail=df.iloc[test][["Hash","Arch","MalwareFamily","days"]].reset_index(drop=True).assign(y_true=y[test])
            def record(method,draw,budget,score,threshold):
                name=f"{method}_{draw}_{budget}"
                detail[name]=score
                records.append(dict(direction=direction,method=method,seed=seed,draw=draw,budget=budget,
                                    threshold=threshold,score_col=name,**ORIGINAL["measures"](y[test],score>threshold)))
            record("source",-1,0,s[test],.5)
            for (draw,budget),idx in selections.items():
                threshold=ORIGINAL["select_threshold"](y[idx],s[idx])
                record("calibrated",draw,budget,s[test],threshold)
                train=np.r_[src,idx]
                rf=ORIGINAL["forest"](seed,2).fit(X[train],y[train])
                record("retrained",draw,budget,rf.predict_proba(X[test])[:,1],.5)
            detail.to_parquet(HERE/f"date_{direction}_{seed}.parquet",index=False)
            print(direction,seed,flush=True)
    pd.concat(splits,ignore_index=True).to_parquet(HERE/"日期隔离固定划分.parquet",index=False)
    write(pd.concat(labels,ignore_index=True),"日期隔离标签清单.csv")
    res=pd.DataFrame(records)
    write(res,"日期隔离逐次结果.csv")
    agg=res.groupby(["direction","method","budget"])[["macro_f1","benign_recall","attack_recall","fp","fn"]].agg(["mean","std"])
    agg.columns=["_".join(c) for c in agg]
    write(agg.reset_index(),"日期隔离汇总.csv")
    cfg={"purpose":"exploratory sensitivity within the same release; SAR timestamps observed post hoc",
         "target":"exclude ARM IDs spanning midnight; within each binary class, first observed day vs remaining days. Reverse exchanges both pools. All source rows retained, their recorded day sets are disjoint from ARM.",
         "label_budget":"24 = 10 benign + 14 attacks; 239 = 97 benign + 142 attacks, matching original ARM budget composition; nested independently for seeds 71,72,73",
         "estimator":"full fusion RF, 200 trees, seeds 42-51, same training order, calibration grid and decision as prior ARM experiment; the year-only stump is separate and diagnostic",
         "scope":"date is a sandbox timestamp proxy, not a verified collection batch or physical device. This within-class construction is not a prospective chronological deployment test. Calendar values are excluded from the 332 model inputs."}
    (HERE/"日期实验协议.json").write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
