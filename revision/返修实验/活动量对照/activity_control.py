"""Recompute an activity-volume control on the verified complete-modalities cohort.
Each observation is one release sample identifier. Only record counts enter models.
Example: python activity_control.py --inventory <path/to/逐哈希样本清单.csv> --output results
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
from sklearn.model_selection import StratifiedKFold

COLUMNS = {"原始Hash标识": "Hash", "架构": "Arch", "家族": "MalwareFamily",
           "PCAP窗口数": "pcap_windows", "SAR行数": "sar_rows", "STRACE行数": "strace_rows"}
CONTROLS = {"PCAP窗口数": ["pcap_windows"], "STRACE记录数": ["strace_rows"],
            "三种记录数": ["pcap_windows", "sar_rows", "strace_rows"]}
SEED = 42


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n":len(y), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "macro_f1": f1_score(y, pred, average="macro"), "mcc": matthews_corrcoef(y, pred),
            "attack_recall": tp/(tp+fn), "benign_recall": tn/(tn+fp)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    df = pd.read_csv(args.inventory, encoding="utf-8-sig").rename(columns=COLUMNS)
    df = df.loc[df["三模态齐全_1是"].eq(1), list(COLUMNS.values())].copy()
    df.sort_values(["Arch", "Hash"], inplace=True, ignore_index=True)
    assert len(df) == 17023 and df.Hash.is_unique and not df.MalwareFamily.eq("Unknown").any()
    df["y_true"] = df.MalwareFamily.ne("Benign").astype("int8")
    y = df.y_true.to_numpy()
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(df, y))
    testfold = np.full(len(y), -1, dtype="int8")
    scores = []
    row_metrics = []
    for fold, (train, test) in enumerate(folds, start=1):
        if (testfold[test] >= 0).any():
            raise ValueError("duplicate out-of-fold evaluation")
        testfold[test] = fold
    assert (testfold >= 1).all()
    for label, cols in CONTROLS.items():
        score = np.empty(len(y))
        pred = np.empty(len(y), dtype=np.int8)
        for fold, (train, test) in enumerate(folds, start=1):
            rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=args.jobs)
            rf.fit(df.loc[train,cols], y[train])
            score[test]=rf.predict_proba(df.loc[test,cols])[:,1]
            pred[test]=rf.predict(df.loc[test,cols])
            row_metrics.append({"配置":label,"范围":f"fold_{fold}",**metrics(y[test],pred[test])})
        row_metrics.append({"配置":label,"范围":"合并折外预测",**metrics(y,pred)})
        for arch in sorted(df.Arch.unique()):
            ix=df.Arch.eq(arch).to_numpy()
            row_metrics.append({"配置":label,"范围":"同分布折外_"+arch,**metrics(y[ix],pred[ix])})
        scores.append(df.loc[:,["Hash","Arch","MalwareFamily","y_true"]].assign(config=label,fold=testfold,score=score,pred=pred))
    params={"experiment":"complete-cohort activity-volume control","rows":len(df),"features":CONTROLS,
            "outer":"5-fold stratified by binary class, seed 42, sorted by Arch and Hash",
            "classifier":"RandomForestClassifier, n_estimators=200, class_weight=balanced, other sklearn defaults",
            "model_seed":SEED,"decision":"sklearn predict (ties assigned to benign)",
            "group":"one observation per original release Hash, unique across architectures",
            "scope":"Internal complete-case, in-distribution evaluation; Unknown absent. Record counts are activity proxies.",
            "software":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__},
            "source_sha256":hashlib.sha256(args.inventory.read_bytes()).hexdigest()}
    args.output.mkdir(parents=True,exist_ok=True)
    results=pd.DataFrame(row_metrics)
    results.to_csv(args.output/"活动量对照结果.csv",index=False,encoding="utf-8-sig")
    pd.concat(scores,ignore_index=True).to_parquet(args.output/"逐文件折外预测.parquet",index=False)
    (args.output/"协议.json").write_text(json.dumps(params,indent=2,ensure_ascii=False),encoding="utf-8")
    print(results.loc[results["范围"]=="合并折外预测"].to_string(index=False))


if __name__ == "__main__":
    main()
