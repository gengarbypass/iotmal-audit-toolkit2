"""Audit out-of-fold volume-matched pairs and exact label conflicts in model inputs."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = ROOT / "返修实验"
AUDIT = ROOT / "返修数据核查"
COUNT = ["pcap_windows", "strace_rows", "sar_rows"]
MODELS = ["三种记录数", "PCAP", "STRACE", "STRACE相对频率", "融合", "融合_屏蔽STRACE"]


def save(frame, name):
    frame.to_csv(HERE / name, index=False, encoding="utf-8-sig")


def exact_conflicts():
    path = AUDIT / "重算表3.py"
    spec = importlib.util.spec_from_file_location("dup_check", path)
    dup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dup)
    cache = PREV / "窗口模型" / "cache"
    X = np.load(cache / "X.npy", mmap_mode="r")
    meta = pd.read_parquet(cache / "meta.parquet", columns=["MalwareFamily"])
    # Match bytes to their canonical numerical equality for signed float zero.
    if any(((chunk == 0) & np.signbit(chunk)).any() for chunk in np.array_split(X, 128)):
        X = np.array(X)
        X[X == 0] = 0
    g = dup.group_equal_rows(X)
    rows = []
    for policy in ("Unknown_as_attack","known_only"):
        keep = meta.MalwareFamily.ne("Unknown").to_numpy() if policy == "known_only" else np.ones(len(g),bool)
        benign = meta.MalwareFamily.eq("Benign").to_numpy()
        n0 = np.bincount(g[keep & benign], minlength=g.max()+1)
        n1 = np.bincount(g[keep & ~benign], minlength=g.max()+1)
        mixed = (n0 > 0) & (n1 > 0)
        errors = np.minimum(n0,n1).sum()
        rows.append(dict(policy=policy,n=int(keep.sum()),distinct_vectors=int(np.count_nonzero(n0+n1)),
                         conflicting_vectors=int(mixed.sum()),windows_in_conflicts=int((n0+n1)[mixed].sum()),
                         unavoidable_empirical_errors=int(errors),empirical_floor=errors/keep.sum()))
        save(pd.DataFrame({"input_group":np.flatnonzero(mixed),"benign_rows":n0[mixed],"attack_rows":n1[mixed]}),
             policy+"_冲突明细.csv")
    save(pd.DataFrame(rows), "全量窗口标签冲突.csv")


def mf1(tn,fp,fn,tp):
    return .5*(2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn))


def volume_match():
    ids = pd.read_csv(AUDIT/"逐哈希样本清单.csv").rename(columns={
        "原始Hash标识":"Hash","PCAP窗口数":"pcap_windows","STRACE行数":"strace_rows","SAR行数":"sar_rows"})
    ids = ids.set_index("Hash")
    activity = pd.read_parquet(PREV/"活动量对照"/"结果"/"逐文件折外预测.parquet").rename(columns={"config":"model"})
    out = pd.read_parquet(PREV/"多模态"/"五折结果"/"逐文件折外预测.parquet")
    pred = pd.concat([activity, out],ignore_index=True)
    pred = pred[pred.model.isin(MODELS)].copy()
    assert len(pred) == 17023*len(MODELS)
    wide = pred.pivot(index=["Hash","Arch","MalwareFamily","y_true","fold"],columns="model",values="pred").reset_index()
    assert wide.Hash.is_unique and wide[MODELS].notna().all().all()
    wide = wide.join(ids[COUNT],on="Hash",validate="one_to_one")
    assert (wide[COUNT]>0).all().all()
    for c in COUNT:
        wide[c+"_bin"] = np.floor(np.log2(wide[c])).astype(int)
        wide[c+"_tight"] = np.floor(np.log(wide[c])/np.log(1.1)).astype(int)
    wide["tie"] = wide.Hash.map(lambda h: hashlib.sha256(("match2026|"+h).encode()).hexdigest())
    schemes = {"network_exact":["pcap_windows"], "joint_volume":[c+"_bin" for c in COUNT],
               "joint_ten_percent":[c+"_tight" for c in COUNT],"all_counts_exact":COUNT}
    records, balances, strata, metrics, all_rows = [], [], [], [], []
    for name, features in schemes.items():
        groups = ["Arch","fold",*features]
        matched = []
        for key, frame in wide.groupby(groups,sort=True):
            by = [frame[frame.y_true==k].sort_values("tie") for k in (0,1)]
            n = min(map(len,by))
            strata.append(dict(scheme=name,stratum=str(key),n_benign=len(by[0]),n_attack=len(by[1]),pairs=n))
            if n:
                group_id = len(matched)
                for cls in (0,1):
                    pair = [f"{group_id}_{i}" for i in range(n)]
                    matched.append(by[cls].iloc[:n].assign(pair=pair, scheme=name))
        sample = pd.concat(matched,ignore_index=True)
        assert sample.groupby("pair").size().eq(2).all() and sample.Hash.is_unique
        all_rows.append(sample.drop(columns=["tie"]))
        for scope,sub in [("all",sample), *list(sample.groupby("Arch"))]:
            classes = [sub[sub.y_true==k].sort_values("pair") for k in (0,1)]
            assert classes[0].pair.tolist()==classes[1].pair.tolist()
            n = len(classes[0])
            records.append(dict(scheme=name,scope=scope,n_pairs=n,n_files=2*n))
            for col in COUNT:
                a,b = [s[col].to_numpy() for s in classes]
                log0,log1 = np.log1p(a),np.log1p(b)
                denom=np.sqrt((np.var(log0)+np.var(log1))/2)
                balances.append(dict(scheme=name,scope=scope,feature=col,benign_median=np.median(a),
                                     attack_median=np.median(b),log1p_SMD=(log1.mean()-log0.mean())/denom if denom else 0))
            for model in MODELS:
                bp,ap = [s[model].to_numpy(dtype=int) for s in classes]
                counts = np.bincount(2*bp+ap,minlength=4)
                # Each draw resamples whole pairs with replacement; four pair-outcome cells suffice.
                B = np.random.default_rng(7401).multinomial(n,counts/n,size=3000)
                fp = B[:,2]+B[:,3]; tp = B[:,1]+B[:,3]
                intervals = np.quantile(mf1(n-fp,fp,n-tp,tp),[.025,.975])
                fp = int(bp.sum()); tp = int(ap.sum())
                metrics.append(dict(scheme=name,scope=scope,model=model,n_benign=n,n_attack=n,
                                    tn=n-fp,fp=fp,fn=n-tp,tp=tp,macro_f1=mf1(n-fp,fp,n-tp,tp),
                                    boot_lo=intervals[0],boot_hi=intervals[1]))
    save(pd.DataFrame(strata),"分层与可匹配数量.csv")
    save(pd.DataFrame(records),"纳入数量.csv")
    save(pd.DataFrame(balances),"活动量平衡.csv")
    save(pd.DataFrame(metrics),"匹配后折外结果.csv")
    pd.concat(all_rows).to_parquet(HERE/"逐对名册与预测.parquet",index=False)
    config = {"scope":"post-stratified evaluation of pre-existing five-fold out-of-fold predictions; exact and ten-percent three-count matches added as a tighter sensitivity after observing residual imbalance at twofold bins",
              "pairing":"same arch, same out-of-fold fold, one distinct attack and one benign; without replacement within scheme",
              "schemes":schemes,"bin":"floor(log(count)/log(base)); base 2 or 1.1; exact schemes use raw counts",
              "tie":"sort ascending SHA256('match2026|'+Hash), independent of scores","uncertainty":"3000 pair bootstrap draws conditional on selected overlap sample, seed 7401; no refitting",
              "exact_conflicts":"all unscaled finite float32 cached model inputs, unsigned zeros, both label policies, collision-free byte sort"}
    (HERE/"协议.json").write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    volume_match()
    exact_conflicts()
