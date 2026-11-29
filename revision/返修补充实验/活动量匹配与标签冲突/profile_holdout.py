"""Internal sensitivity to repeated 181-dimensional STRACE profiles, independent of a template ID."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"返修实验"/"多模态"


def write(df,name):
    df.to_csv(HERE/name,index=False,encoding="utf-8-sig")


def summary(y, pred):
    y=np.asarray(y,dtype=bool); pred=np.asarray(pred,dtype=bool)
    tn=int((~y & ~pred).sum()); fp=int((~y & pred).sum())
    fn=int((y & ~pred).sum()); tp=int((y & pred).sum())
    return dict(n=len(y),n_benign=tn+fp,n_attack=tp+fn,tn=tn,fp=fp,fn=fn,tp=tp,
                macro_f1=f1_score(y,pred,average="macro") if y.any() and (~y).any() else np.nan,
                attack_recall=tp/(tp+fn) if tp+fn else np.nan,
                benign_recall=tn/(tn+fp) if tn+fp else np.nan)


def main():
    df=pd.read_parquet(BASE/"features.parquet").sort_values(["Arch","Hash"],ignore_index=True)
    st=df.filter(regex="^st_")
    mat=np.ascontiguousarray(st.to_numpy(dtype=np.float32))
    assert np.isfinite(mat).all() and mat.shape==(17023,181)
    mat[mat==0]=0
    raw=mat.view(np.dtype((np.void,mat.dtype.itemsize*mat.shape[1]))).ravel()
    _,groups=np.unique(raw,return_inverse=True)
    roles=pd.read_csv(BASE/"ARM全预算结果"/"固定队列.csv").set_index("Hash").role
    meta=df[["Hash","Arch","MalwareFamily"]].copy().assign(profile=groups)
    meta["role"]=meta.Hash.map(roles)
    meta["y_true"]=df.MalwareFamily.ne("Benign").astype("int8")
    meta["cover_fold"]=-1
    rows=[]; splits=[]
    for fold,(train,test) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(mat,meta.y_true,groups),1):
        assert not np.intersect1d(groups[train],groups[test]).size and meta.cover_fold.iloc[test].eq(-1).all()
        meta.loc[test,"cover_fold"]=fold
        splits.append((train,test))
    predcols={}
    configs={"STRACE":mat,"融合":df.filter(regex="^(pc_|sa_|st_)").to_numpy(dtype=np.float32)}
    for name,x in configs.items():
        score=np.empty(len(x))
        for fold,(train,test) in enumerate(splits,1):
            clf=RandomForestClassifier(n_estimators=200,class_weight="balanced",random_state=42,n_jobs=2)
            clf.fit(x[train],meta.y_true.iloc[train])
            score[test]=clf.predict_proba(x[test])[:,1]
            rows.append(dict(model=name,fold=str(fold),**summary(meta.y_true.iloc[test],score[test]>.5)))
        rows.append(dict(model=name,fold="pooled",**summary(meta.y_true,score>.5)))
        predcols[name]=score
    for key,values in predcols.items(): meta[key]=values
    meta.to_parquet(HERE/"调用特征整组留出逐文件.parquet",index=False)
    write(pd.DataFrame(rows),"整组留出五折结果.csv")
    composition=[]
    for (arch,klass),g in meta.groupby(["Arch","y_true"]):
        counts=g.profile.value_counts()
        composition.append(dict(Arch=arch,y_true=klass,n=len(g),unique_profiles=len(counts),largest=counts.max(),
                                largest_share=counts.max()/len(g),top5_share=counts.nlargest(5).sum()/len(g),
                                unique_to_one_file=int((counts==1).sum())))
    write(pd.DataFrame(composition),"各架构调用特征重复度.csv")
    train_profiles=set(meta.loc[meta.role.eq("source_train"),"profile"])
    dev_profiles=set(meta.loc[meta.role.eq("target_development"),"profile"])
    arm_dev_benign=meta[meta.role.eq("target_development") & meta.y_true.eq(0)]
    dominant=arm_dev_benign.profile.value_counts().idxmax()
    testmeta=meta.loc[meta.role.eq("target_test"),["Hash","y_true","profile"]].set_index("Hash")
    testmeta["seen_in_source"]=testmeta.profile.isin(train_profiles)
    testmeta["seen_in_any_ARM_dev"]=testmeta.profile.isin(dev_profiles)
    testmeta.to_parquet(HERE/"ARM固定测试特征覆盖.parquet")
    byid=meta.set_index("Hash").profile
    arm=BASE/"ARM全预算结果"
    draws=pd.read_csv(arm/"目标标签清单.csv")
    sels={(q,b):set(byid.loc[g.Hash]) for (q,b),g in draws.groupby(["draw_seed","budget"])}
    runs=pd.read_csv(arm/"逐种子逐抽样结果.csv")
    overlay=[]
    for seed,grp in runs.groupby("model_seed"):
        scores=pd.read_parquet(arm/"按模型种子"/f"predictions_{seed}.parquet").set_index("Hash")
        aligned=testmeta.loc[scores.index]
        assert aligned.index.is_unique and len(aligned)==3834
        for rec in grp.itertuples():
            if rec.budget not in (0,24,239): continue
            seen=aligned.profile.isin(sels.get((rec.draw_seed,rec.budget),set()))
            masks={"all":np.ones(len(aligned),bool),
                   "unseen_in_all_source_and_dev":~(aligned.seen_in_source|aligned.seen_in_any_ARM_dev),
                   "dominant_dev_benign_profile":aligned.profile.eq(dominant),
                   "other_profiles":aligned.profile.ne(dominant),
                   "seen_in_drawn_ARM":seen,"unseen_in_drawn_ARM":~seen}
            for scope,keep in masks.items():
                overlay.append(dict(seed=seed,draw=rec.draw_seed,budget=rec.budget,method=rec.method,scope=scope,
                                    **summary(aligned.loc[keep,"y_true"],scores.loc[keep,rec.score_column]>rec.threshold)))
    write(pd.DataFrame(overlay),"ARM去除重复特征子集.csv")
    config={"group":"all 181 released log1p syscall totals, union across architecture, missing columns encoded zero as in model input; exact float32 values; no labels used to construct equality",
            "cv":"stratified group 5-fold, split and model seed=42; label stratification approximate under indivisible large profiles",
            "arm":"original fixed ARM predictions; secondary robustness inspection. The strict subset uses no profiles present in any non-ARM source or any of the 958 target-development files; same subset for all budgets and methods.",
            "interpretation":"A repeated observed STRACE input can occur across distinct programs. Its equality provides no validated template or collection batch identifier. Architecture/class coverage must be reported with scores."}
    (HERE/"特征整组留出协议.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
