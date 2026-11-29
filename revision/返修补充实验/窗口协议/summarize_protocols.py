"""Assemble Table 4 from per-window outputs and quantify paired Unknown-policy effects."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

from run_protocols import BASE, CACHE, PRIMARY, PROTOCOLS, SEEDS, REFERENCE, GROUPS, digest

sys.dont_write_bytecode=True
sys.path.insert(0,str(PRIMARY))
from evaluate_window import read_predictions, per_file, decisions, confusion_by_hash, point

METRICS=["accuracy","macro_f1","mcc","attack_recall","benign_fpr"]
TREND_METRICS=["macro_f1","attack_recall"]


def fixed_fpr(val,test):
    benign=np.sort(val.loc[val.y_true.eq(0),"score"].to_numpy(dtype=np.float64))
    k=len(benign)//1000
    threshold=float(np.nextafter(benign[-k-1],np.inf))
    pred=test.score.to_numpy(dtype=np.float64)>=threshold
    y=test.y_true.to_numpy()==1
    return dict(fpr_validation_budget=.001,fpr_threshold=threshold,
                recall_at_fpr_budget=float(pred[y].mean()),actual_test_fpr=float(pred[~y].mean()),
                validation_benign_n=len(benign),validation_fp=int((benign>=threshold).sum()),
                fpr_test_fp=int(pred[~y].sum()))


def validation_checks(scores,meta,ids,group):
    if len(scores)!=len(ids) or not np.array_equal(scores.row_id.to_numpy(),ids):
        raise ValueError(f"{group}: unexpected score rows")
    for col in ("Hash","Arch","MalwareFamily","y_true"):
        if not np.array_equal(scores[col],meta.iloc[ids][col]):
            raise ValueError(f"{group}: mismatch with cache, {col}")


def cohort_rows(frame,binary,tau,operating,learned_ids):
    seen=binary.index.isin(learned_ids)
    shared=dict(test_ids_seen_in_selected_training=int(seen.sum()),
                test_windows_from_ids_seen_in_selected_training=int(binary.windows.to_numpy()[seen].sum()),
                test_unique_ids=len(binary),threshold=tau)
    result=[]
    for level in ("window","per_binary"):
        if level=="window":
            counts=confusion_by_hash(binary,binary.windows,binary.positive_windows).sum(0)
        else:
            counts=confusion_by_hash(binary,np.ones(len(binary),dtype=np.int64),decisions(binary,30)).sum(0)
        result.append(dict(level=level,**shared,**point(counts),**(operating if level=="window" else {})))
    return result


def check_run(protocol,seed,meta,role,unknown,sink):
    directory=REFERENCE if protocol=="hash_attack" and seed==42 else BASE/protocol/f"seed{seed}"
    complete=directory/"complete.json"
    if not complete.exists():return [],None
    doc=json.loads(complete.read_text(encoding="utf-8"))
    threshold_doc=json.loads((directory/"window_threshold.json").read_text(encoding="utf-8"))
    conf=json.loads((directory/"training_config.json").read_text(encoding="utf-8"))
    if not doc["run_id"]==conf["run_id"]==threshold_doc["run_id"]:
        raise ValueError("Mismatched experiment run IDs")
    window_split,policy=protocol.split("_")
    keep=(~unknown if policy=="exclude" else np.ones(len(meta),bool))
    test_ids=np.flatnonzero((role==2)&keep)
    val_ids=np.flatnonzero((role==1)&keep)
    train_ids=np.load(directory/"balanced_row_ids.npz")["train"]
    assert np.all((role[train_ids]==0) & keep[train_ids])
    trained_on=pd.Index(meta.iloc[train_ids].Hash.unique())
    val=read_predictions(directory/"validation_predictions.parquet","validation")
    test=read_predictions(directory/"test_predictions.parquet","test")
    validation_checks(val,meta,val_ids,"validation")
    validation_checks(test,meta,test_ids,"test")
    tau=threshold_doc["window_threshold"]
    binary=per_file(test,tau)
    binary["q30_prediction"]=decisions(binary,30)
    binary["exposed_ID_in_balanced_train"]=binary.index.isin(trained_on)
    binary.to_parquet(sink/f"{protocol}_seed{seed}_files.parquet",compression="zstd")
    base=dict(protocol=window_split,policy=policy,model_seed=seed,run_id=doc["run_id"])
    rows=[]
    for sub in ("full","known_only_rescore"):
        if sub=="known_only_rescore" and policy=="exclude":continue
        tests=test if sub=="full" else test[test.MalwareFamily.str.lower()!="unknown"]
        files=binary if sub=="full" else binary[binary.MalwareFamily.str.lower()!="unknown"]
        for entry in cohort_rows(tests,files,tau,fixed_fpr(val,tests),trained_on):
            rows.append(dict(**base,cohort=sub,**entry))
    receipt=dict(**base,input_rows=len(meta),selected_train_n=len(train_ids),validation_n=len(val_ids),
                 test_n=len(test_ids),best_epoch=doc["best_epoch"],trained_epochs=doc["completed_epochs"],
                 threshold=tau,validation_predictions_sha256=digest(directory/"validation_predictions.parquet"),
                 test_predictions_sha256=digest(directory/"test_predictions.parquet"),
                 balanced_rows_sha256=digest(directory/"balanced_row_ids.npz"))
    return rows,receipt


def write_summary(directory,frame):
    full=frame[frame.cohort=="full"].copy()
    full["benign_n"]=full.tn+full.fp
    full["attack_n"]=full.tp+full.fn
    table=full.groupby(["protocol","policy","level"],sort=False)
    nums=table[METRICS+["recall_at_fpr_budget","actual_test_fpr"]].agg(["mean","std"])
    nums.columns=["_".join(x) for x in nums.columns]
    denom=table.agg(seed_n=("model_seed","nunique"), test_n=("n","first"),test_unique_ids=("test_unique_ids","first"),
                    benign_n=("benign_n","first"),attack_n=("attack_n","first"))
    for key,block in table:
        assert block.n.nunique()==1 and (block.tn+block.fp).nunique()==1 and (block.tp+block.fn).nunique()==1
    pd.concat([denom,nums],axis=1).to_csv(directory/"table4_summary.csv",encoding="utf-8-sig")
    records=[]
    for (split,seed,level),part in frame.groupby(["protocol","model_seed","level"]):
        keyed=part.set_index(["policy","cohort"])
        for effect,left,right in [
            ("remove_Unknown_from_scoring_fixed_model",("attack","known_only_rescore"),("attack","full")),
            ("retrain_without_Unknown_on_same_known_test",("exclude","full"),("attack","known_only_rescore")),
            ("total_policy_change",("exclude","full"),("attack","full"))]:
            if left not in keyed.index or right not in keyed.index:continue
            a,b=keyed.loc[left],keyed.loc[right]
            if effect.startswith("retrain"):assert a.n==b.n and a.test_unique_ids==b.test_unique_ids
            entry=dict(protocol=split,model_seed=seed,level=level,effect=effect,n_left=int(a.n),n_right=int(b.n))
            entry.update({k:a[k]-b[k] for k in METRICS})
            records.append(entry)
    paired=pd.DataFrame(records)
    if paired.empty:return
    paired.to_csv(directory/"unknown_paired_deltas_per_seed.csv",index=False,encoding="utf-8-sig")
    summary=[]
    for group,items in paired.groupby(["protocol","level","effect"]):
        for metric in TREND_METRICS:
            v=items[metric].to_numpy(); mean=v.mean()
            sd=v.std(ddof=1) if len(v)>1 else np.nan
            width=t.ppf(.975,len(v)-1)*sd/np.sqrt(len(v)) if len(v)>1 else np.nan
            summary.append(dict(protocol=group[0],level=group[1],effect=group[2],metric=metric,
                n_seeds=len(v),mean_difference=mean,sd_across_paired_seeds=sd,seed_min=v.min(),
                seed_max=v.max(),t_lower95=mean-width,t_upper95=mean+width))
    pd.DataFrame(summary).to_csv(directory/"unknown_paired_summary.csv",index=False,encoding="utf-8-sig")


def write_final_note(directory,frame,receipts):
    full=frame[frame.cohort=="full"]
    lines=["返修表 4 与 Unknown 标签处理敏感性","",
        "每项使用相同的训练种子 42、43、44 和固定的测试记录。以下为三次运行的均值 ± 样本标准差。",
        "按标识组在训练、验证、测试间无标识交叠。行随机组按文件聚合时，同一标识的其他窗口可能已被模型见过。",
        "", "划分／Unknown 策略　　测试窗口 / 测试标识　　窗级 macro-F1　　文件级 macro-F1　　文件级攻击召回"]
    for protocol in ("hash","row"):
        for policy in ("attack","exclude"):
            data=full[(full.protocol==protocol)&(full.policy==policy)]
            w=data[data.level=="window"]; b=data[data.level=="per_binary"]
            assert len(w)==len(b)==3 and set(w.model_seed)==set(SEEDS)
            values=[f"{v.mean():.5f} ± {v.std(ddof=1):.5f}" for v in (w.macro_f1,b.macro_f1,b.attack_recall)]
            label=("按标识" if protocol=="hash" else "行随机")+"／"+("计攻击" if policy=="attack" else "排除")
            lines.append(f"{label}　　{int(w.n.iloc[0]):,} / {int(b.n.iloc[0]):,}　　"+"　　".join(values))
    lines.extend(["","文件级攻击召回的配对差值（百分点，均值 ± 跨种子标准差）"])
    deltas=pd.read_csv(directory/"unknown_paired_summary.csv")
    for protocol in ("hash","row"):
        d=deltas[(deltas.protocol==protocol)&(deltas.level=="per_binary")&(deltas.metric=="attack_recall")].set_index("effect")
        for effect,label in [("remove_Unknown_from_scoring_fixed_model","原模型仅剔除 Unknown 再计分"),
                ("retrain_without_Unknown_on_same_known_test","在同一批已知测试样本上比较排除后重训与原模型"),
                ("total_policy_change","完整排除政策的总差值")]:
            r=d.loc[effect]
            lines.append(f"{'按标识' if protocol=='hash' else '行随机'}，{label}：{r.mean_difference*100:+.3f} ± {r.sd_across_paired_seeds*100:.3f} 个百分点。")
    lines.extend(["","总计 12 个模型配置，其中按标识、Unknown 计攻击、seed42 引自此前完整的本机实验（8 个 CPU 线程），其余 11 个为这轮新拟合（各 3 个 CPU 线程）。",
        "三次训练共用固定的测试样本，跨种子离散度只描述重复训练的波动。每种子的阈值、实际分母、混淆计数、验证选定的低误报工作点和差值明细见同目录 CSV。"])
    (directory/"表4与标签敏感性.txt").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    info=dict(runs=len(receipts),seeds=list(SEEDS),protocols=list(PROTOCOLS),
              runner_sha256=digest(BASE/"run_protocols.py"),summary_code_sha256=digest(Path(__file__)),
              row_split_sha256=digest(BASE/"row_random_split.npy"),cache_manifest_sha256=digest(CACHE/"manifest.json"),
              per_seed_metrics_sha256=digest(directory/"per_seed_metrics.csv"))
    (directory/"verified_complete.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--require-all",action="store_true")
    args=parser.parse_args()
    out=BASE/"evaluation"; out.mkdir(exist_ok=True)
    files=out/"file_predictions"; files.mkdir(exist_ok=True)
    meta=pd.read_parquet(CACHE/"meta.parquet")
    roles={"row":np.load(BASE/"row_random_split.npy"),"hash":pd.Categorical(meta.split,categories=GROUPS).codes}
    unknown=meta.MalwareFamily.str.lower().eq("unknown").to_numpy(dtype=bool)
    rows,receipts=[],[]
    for s in SEEDS:
        for p in PROTOCOLS:
            r,stamp=check_run(p,s,meta,roles[p.split("_")[0]],unknown,files)
            rows.extend(r)
            if stamp:receipts.append(stamp)
    if args.require_all and len(receipts)!=len(SEEDS)*len(PROTOCOLS):
        raise RuntimeError(f"Only {len(receipts)} complete runs")
    result=pd.DataFrame(rows)
    result.to_csv(out/"per_seed_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(receipts).to_csv(out/"run_receipts.csv",index=False,encoding="utf-8-sig")
    write_summary(out,result)
    if args.require_all:
        write_final_note(out,result,receipts)
    print(f"Evaluated {len(receipts)} complete fits and {len(result)} cohort-level rows")


if __name__=="__main__":
    main()
