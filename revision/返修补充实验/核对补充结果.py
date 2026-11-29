"""Recompute key revision metrics directly from saved row-level or per-file outputs."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

BASE=Path(__file__).resolve().parent
OLD=BASE.parent/"返修实验"


def check_result(y,pred,rec):
    counts=confusion_matrix(y,pred,labels=[0,1]).ravel()
    np.testing.assert_array_equal(counts,[getattr(rec,key) for key in ("tn","fp","fn","tp")])
    np.testing.assert_allclose(f1_score(y,pred,average="macro"),rec.macro_f1,rtol=0,atol=1e-12)


def verify():
    receipt={}
    model=BASE/"分类器与域偏移"/"结果"
    df=pd.read_csv(model/"逐模型结果.csv")
    for row in df.itertuples():
        x=pd.read_parquet(model/f"{row.stage}_{row.seed}.parquet",columns=["Hash","y_true",row.model])
        assert x.Hash.is_unique and len(x)==(3405 if row.stage=="ID" else 3834)
        check_result(x.y_true,x[row.model]>.5,row)
    receipt["classifier_metric_rows"]=len(df)
    dates=BASE/"采集日期与短足迹"
    day_scores=pd.read_parquet(dates/"仅年份诊断折外预测.parquet")
    assert day_scores.Hash.is_unique and len(day_scores)==17023
    check_result(day_scores["class"].eq("attack"),day_scores.calendar_only_pred,
                 next(pd.read_csv(dates/"仅年份诊断结果.csv").itertuples()))
    role=pd.read_parquet(dates/"日期隔离固定划分.parquet")
    labels=pd.read_csv(dates/"日期隔离标签清单.csv")
    dated=pd.read_csv(dates/"日期隔离逐次结果.csv")
    for direction,g in role.groupby("direction"):
        assert g.Hash.is_unique and len(g)==17023
        pools={name:set(a.Hash) for name,a in g.groupby("role")}
        all_days={name:set(dt for text in a.days for dt in text.split("|")) for name,a in g.groupby("role")}
        assert all_days["ARM_test"].isdisjoint(all_days["ARM_dev"]|all_days["source"])
        for (draw,budget),a in labels[labels.direction.eq(direction)].groupby(["draw","budget"]):
            assert len(a)==budget and a.Hash.is_unique and set(a.Hash)<=pools["ARM_dev"]
        for seed,v in dated[dated.direction.eq(direction)].groupby("seed"):
            s=pd.read_parquet(dates/f"date_{direction}_{seed}.parquet")
            assert s.Hash.is_unique and set(s.Hash)==pools["ARM_test"]
            for row in v.itertuples():
                check_result(s.y_true,s[row.score_col]>row.threshold,row)
    assert len(dated)==260
    receipt["day_isolated_metrics"]=len(dated)
    extra=BASE/"无标签适配与留家族诊断"
    methods=pd.read_csv(extra/"ARM无监督逐种子.csv")
    s=pd.read_parquet(extra/"ARM无监督逐文件分数.parquet")
    for row in methods.itertuples():
        check_result(s.y_true,s[f"{row.method}_{row.seed}"]>.5,row)
    receipt["CORAL_and_controls"]=len(methods)
    nov=pd.read_parquet(extra/"留家族逐文件分数.parquet")
    results=pd.read_csv(extra/"留家族拒识结果.csv")
    for (held,seed),p in nov.groupby(["held_family","seed"]):
        ref=results[(results.held_family==held)&(results.seed==seed)].set_index("group")
        assert p.Hash.is_unique and (p.rejected==(p.novelty_score>p.threshold)).all()
        mask=p.group.ne("released_Unknown")
        auc=roc_auc_score(p.loc[mask,"group"].eq("held_family"),p.loc[mask,"novelty_score"])
        assert np.allclose(ref.AUROC_held_vs_other_known,auc)
        for key,g in p.groupby("group"):
            assert len(g)==ref.loc[key,"n"] and g.rejected.sum()==ref.loc[key,"rejected"]
    receipt["novelty_rows"]=len(results)
    act=BASE/"活动量匹配与标签冲突"
    pairs=pd.read_parquet(act/"逐对名册与预测.parquet")
    scored=pd.read_csv(act/"匹配后折外结果.csv")
    for (scheme,pair),g in pairs.groupby(["scheme","pair"]):
        assert g.Hash.is_unique and sorted(g.y_true)==[0,1] and g.Arch.nunique()==g.fold.nunique()==1
    for row in scored.itertuples():
        mask=pairs.scheme.eq(row.scheme)
        if row.scope!="all":
            mask &= pairs.Arch.eq(row.scope)
        g=pairs[mask]
        check_result(g.y_true,g[row.model],row)
    receipt["matched_metrics"]=len(scored)
    profiles=pd.read_parquet(act/"调用特征整组留出逐文件.parquet")
    assert profiles.Hash.is_unique and profiles.groupby("profile").cover_fold.nunique().max()==1
    for row in pd.read_csv(act/"整组留出五折结果.csv").itertuples():
        g=profiles if row.fold=="pooled" else profiles.loc[profiles.cover_fold.eq(int(row.fold))]
        check_result(g.y_true,g[row.model]>.5,row)
    receipt["unique_STRACE_profiles"]=int(profiles.profile.nunique())
    table4=BASE/"窗口协议"/"evaluation"
    stats=pd.read_csv(table4/"per_seed_metrics.csv")
    full=stats.loc[stats.cohort.eq("full")]
    assert len(full)==24 and len(full[["protocol","policy","model_seed"]].drop_duplicates())==12
    assert full.groupby(["protocol","policy","level"]).model_seed.nunique().eq(3).all()
    test_rows=0
    for (protocol,policy,seed),run in stats.groupby(["protocol","policy","model_seed"]):
        path=BASE/"窗口协议"/f"{protocol}_{policy}"/f"seed{seed}"
        if (protocol,policy,seed)==("hash","attack",42):
            path=OLD/"窗口模型"/"run_seed42"
        pred=pd.read_parquet(path/"test_predictions.parquet",columns=["row_id","Hash","MalwareFamily","y_true","score"])
        assert pred.row_id.is_unique
        test_rows+=len(pred)
        for cohort,v in run.groupby("cohort"):
            part=pred if cohort=="full" else pred[pred.MalwareFamily.ne("Unknown")]
            assert v.threshold.nunique()==1
            called=part.score.to_numpy(dtype=float)>=v.threshold.iloc[0]
            bi=part.assign(called=called).groupby("Hash",sort=False).agg(y=("y_true","first"),n=("called","size"),k=("called","sum"))
            for rec in v.itertuples():
                if rec.level=="window":
                    check_result(part.y_true,called,rec)
                else:
                    check_result(bi.y,10*bi.k>=3*bi.n,rec)
    receipt["window_test_predictions_rescored"]=test_rows
    for row in full.itertuples():
        assert row.n==row.tn+row.fp+row.fn+row.tp
        f1=.5*(2*row.tp/(2*row.tp+row.fp+row.fn)+2*row.tn/(2*row.tn+row.fp+row.fn))
        assert np.isclose(row.macro_f1,f1,rtol=0,atol=1e-12)
    receipt["main_protocol_seed_unit_rows"]=len(full)
    loss=BASE/"窗口损失敏感性"
    lc=pd.read_csv(loss/"损失函数对照.csv")
    overlap=pd.read_csv(loss/"漏检交集.csv")
    assert len(lc)==4 and len(overlap)==2
    for row in overlap.itertuples():
        assert row.common+row.union==row.bce_fn+row.focal_fn and np.isclose(row.common/row.union,row.fn_jaccard)
    receipt["loss_comparison_rows"]=len(lc)
    a=json.loads((BASE/"跨架构"/"results"/"verification.json").read_text(encoding="utf8"))
    b=json.loads((BASE/"轻量化与开销"/"结果"/"selection_and_validation_checks.json").read_text(encoding="utf8"))
    assert a["targets"]==4
    receipt["cross_architecture"]=a["metric_rows"]
    receipt["nested_selection_check"]=b
    experiment=BASE/"WSL2良性误报"
    subprocess.run([sys.executable,"-B","-X","utf8",str(experiment/"verify_wsl.py")],check=True)
    external=json.loads((experiment/"result.json").read_text(encoding="utf8"))
    receipt["WSL2_external_benign"]={"executables":external["primary"]["n"],"false_positives":external["primary"]["false_positive"],
                                      "runs":external["total_runs"],"model_sha256":external["model_sha256"]}
    receipt["scope"]="Release analyses are internal. WSL2 is a separate external benign-only evaluation on distinct Ubuntu executables."
    (BASE/"补充实验核验.json").write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    verify()
