"""Fixed-budget unlabeled alignment, and a known-family holdout novelty proxy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PREV = HERE.parents[1] / "返修实验"
MM = PREV / "多模态"


def write(df,name):
    df.to_csv(HERE/name,index=False,encoding="utf-8-sig")


def symmetric_power(cov, power):
    vals, vecs = np.linalg.eigh(cov)
    if vals.min() <= 0:
        raise ValueError("regularized covariance is not positive definite")
    return (vecs * vals**power) @ vecs.T


def coral():
    data = pd.read_parquet(MM/"features.parquet").sort_values(["Arch","Hash"],ignore_index=True)
    roles = pd.read_csv(MM/"ARM全预算结果"/"固定队列.csv").set_index("Hash").loc[data.Hash,"role"].to_numpy()
    src,dev,test = [np.flatnonzero(roles==s) for s in ["source_train","target_development","target_test"]]
    assert (len(src),len(dev),len(test)) == (12231,958,3834)
    X = data.filter(regex="^(pc_|sa_|st_)").to_numpy(np.float64)
    normalize = StandardScaler().fit(X[src])
    src_x,dev_x = normalize.transform(X[src]),normalize.transform(X[dev])
    cov_s,cov_t = [np.cov(a,rowvar=False) for a in [src_x,dev_x]]
    ridge = np.eye(X.shape[1])
    transform = symmetric_power(cov_s+ridge,-.5) @ symmetric_power(cov_t+ridge,.5)
    aligned = ((src_x - src_x.mean(axis=0)) @ transform + dev_x.mean(axis=0)).astype(np.float32)
    # Neither ARM labels nor test features are accessed to estimate the transform.
    ys=data.MalwareFamily.iloc[src].ne("Benign").to_numpy(dtype=int)
    test_x = normalize.transform(X[test]).astype(np.float32)
    yt = data.MalwareFamily.iloc[test].ne("Benign").to_numpy(dtype=int)
    pred = data.iloc[test][["Hash","MalwareFamily"]].reset_index(drop=True).assign(y_true=yt)
    rows=[]
    for seed in range(42,52):
        # Identity control shares the exact same precision and harmless unit conversion as the alignment arm.
        ref = pd.read_parquet(MM/"ARM全预算结果"/"按模型种子"/f"predictions_{seed}.parquet").set_index("Hash")
        raw = ref.loc[pred.Hash,"source_-1_0"].to_numpy()
        for name,train_x in [("standardized_source_RF",src_x.astype(np.float32)),("CORAL_RF",aligned),("raw_source_RF",None)]:
            if train_x is None:
                score=raw
            else:
                clf=RandomForestClassifier(n_estimators=200,class_weight="balanced",random_state=seed,n_jobs=2)
                clf.fit(train_x,ys)
                score=clf.predict_proba(test_x)[:,1]
            phat=score>.5
            tn,fp,fn,tp=confusion_matrix(yt,phat).ravel()
            pred[f"{name}_{seed}"]=score
            rows.append(dict(method=name,seed=seed,source_labels=len(src),target_unlabeled=len(dev) if name=="CORAL_RF" else 0,
                             target_labels=0,n_test=len(test),tn=tn,fp=fp,fn=fn,tp=tp,macro_f1=f1_score(yt,phat,average="macro"),
                             benign_recall=tn/(tn+fp),attack_recall=tp/(tp+fn)))
    pred.to_parquet(HERE/"ARM无监督逐文件分数.parquet",index=False)
    stats=pd.DataFrame(rows)
    write(stats,"ARM无监督逐种子.csv")
    summary=stats.groupby("method")[["macro_f1","benign_recall","attack_recall"]].agg(["mean","std"])
    summary.columns=["_".join(c) for c in summary]
    write(summary.reset_index(),"ARM无监督汇总.csv")


def network_files():
    cache=PREV/"窗口模型"/"cache"
    x=np.load(cache/"X.npy",mmap_mode="r")
    meta=pd.read_parquet(cache/"meta.parquet")
    idx,names=pd.factorize(meta.Hash,sort=True)
    n=np.bincount(idx)
    cols=json.loads((cache/"manifest.json").read_text(encoding="utf8"))["feature_names"]
    feats={}
    for j,name in enumerate(cols):
        c=np.asarray(x[:,j],dtype=np.float64)
        means=np.bincount(idx,weights=c)/n
        ss=np.bincount(idx,weights=(c-means[idx])**2)
        feats["mean_"+name]=means
        feats["std_"+name]=np.sqrt(ss/np.maximum(1,n-1))
    feats["window_count"]=n
    data=meta[["Hash","Arch","MalwareFamily","split"]].drop_duplicates().set_index("Hash").loc[names].rename_axis("Hash").reset_index()
    assert data.Hash.is_unique and len(data)==20273
    return data,pd.DataFrame(feats).to_numpy(dtype=np.float32)


def wilson(k,n):
    z=norm.ppf(.975); p=k/n; denom=1+z*z/n
    c=(p+z*z/(2*n))/denom
    d=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0.,c-d),min(1.,c+d)


def novelty():
    data,x=network_files()
    known=~data.MalwareFamily.isin(["Unknown","Benign"])
    records,details=[],[]
    for fam in ["Mirai","DarkNexus","Gafgyt","Generic"]:
        rest=known & data.MalwareFamily.ne(fam)
        tr=rest & data.split.eq("train")
        va=rest & data.split.eq("validation")
        te=data.split.eq("test") & data.MalwareFamily.ne("Benign")
        test=data[te].copy().reset_index(drop=True)
        test["group"]=np.select([test.MalwareFamily.eq(fam),test.MalwareFamily.eq("Unknown")],
                                ["held_family","released_Unknown"],default="other_known")
        for seed in (42,43,44):
            detector=IsolationForest(n_estimators=200,max_samples="auto",random_state=seed,n_jobs=2).fit(x[tr])
            threshold=float(np.quantile(-detector.score_samples(x[va]),.95,method="higher"))
            score=-detector.score_samples(x[te])
            part=test.assign(held_family=fam,seed=seed,novelty_score=score,threshold=threshold,rejected=score>threshold)
            details.append(part)
            valid=part.group.ne("released_Unknown")
            auc=roc_auc_score(part.loc[valid,"group"].eq("held_family"),score[valid])
            for group,sub in part.groupby("group"):
                k=int(sub.rejected.sum()); n=len(sub); lo,hi=wilson(k,n)
                records.append(dict(held_family=fam,seed=seed,group=group,n_train=int(tr.sum()),
                                    n_threshold=int(va.sum()),threshold=threshold,n=n,rejected=k,fraction=k/n,
                                    wilson_lo=lo,wilson_hi=hi,AUROC_held_vs_other_known=auc))
    write(pd.DataFrame(records),"留家族拒识结果.csv")
    pd.concat(details,ignore_index=True).to_parquet(HERE/"留家族逐文件分数.parquet",index=False)


if __name__=="__main__":
    cfg={"coral":"Source-only z scaling, centered CORAL with cov + I, source whiten/recolor, target-development mean restored. RF200 balanced, default threshold >0.5.",
         "source":"Sun et al., Return of Frustratingly Easy Domain Adaptation (2016), https://ojs.aaai.org/index.php/AAAI/article/view/10306",
         "access":"958 unlabeled target development files available to CORAL. No target test statistics used for adaptation. The released fixed test/development partition was stratified when created.",
         "novelty":"Conditional on labeled attacks; fit IsolationForest on other named attack families, use their validation novelty scores for the 95th-percentile threshold, then screen independent held-family, other-known and Unknown test files. PCAP mean/sample SD over 37 variable columns plus window count (75).",
         "scope":"Four prespecified more numerous families; Unknown has no verified novelty/noise ground truth. Wilson intervals condition on each fitted seed."}
    (HERE/"协议.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8")
    with threadpool_limits(limits=2):
        coral()
        novelty()
