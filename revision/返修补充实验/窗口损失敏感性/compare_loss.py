"""Compare predictions from paired seed-42 BCE and focal-loss training runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

HERE=Path(__file__).resolve().parent
REFERENCE=HERE.parents[1]/"返修实验"/"窗口模型"/"run_seed42"


def main():
    runs={"BCE":REFERENCE,"focal_gamma2":HERE/"run_seed42"}
    with np.load(REFERENCE/"balanced_row_ids.npz") as a, np.load(HERE/"run_seed42"/"balanced_row_ids.npz") as b:
        assert set(a.files)==set(b.files) and all(np.array_equal(a[key],b[key]) for key in a.files)
    with np.load(REFERENCE/"standard_scaler.npz") as a, np.load(HERE/"run_seed42"/"standard_scaler.npz") as b:
        assert set(a.files)==set(b.files) and all(np.array_equal(a[key],b[key]) for key in a.files)
    rows=[]; fnsets={}; base_ids=None
    for method,directory in runs.items():
        cfg=json.loads((directory/"window_threshold.json").read_text(encoding="utf8"))
        threshold=cfg["window_threshold"]
        data=pd.read_parquet(directory/"test_predictions.parquet")
        decision=data.score.to_numpy(dtype=float)>=threshold
        if base_ids is None:
            base_ids=data.row_id.to_numpy()
        else:
            assert np.array_equal(base_ids,data.row_id)
        binaries=data.assign(positive=decision).groupby("Hash",sort=True).agg(
            y_true=("y_true","first"),windows=("y_true","size"),positive=("positive","sum"))
        binary_pred=10*binaries.positive>=3*binaries.windows
        for level,ids,y,pred in [("window",data.row_id,data.y_true,decision),
                                 ("per_binary_q30",binaries.index,binaries.y_true,binary_pred)]:
            tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
            rows.append(dict(method=method,level=level,threshold=threshold,n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,
                             macro_f1=f1_score(y,pred,average="macro"),attack_recall=tp/(tp+fn)))
            fnsets[method,level]=set(np.asarray(ids)[np.asarray(y,dtype=bool)&~np.asarray(pred,dtype=bool)])
    overlaps=[]
    for level in ("window","per_binary_q30"):
        a,b=fnsets["BCE",level],fnsets["focal_gamma2",level]
        overlaps.append(dict(level=level,bce_fn=len(a),focal_fn=len(b),common=len(a&b),union=len(a|b),
                             fn_jaccard=len(a&b)/len(a|b)))
    pd.DataFrame(rows).to_csv(HERE/"损失函数对照.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(overlaps).to_csv(HERE/"漏检交集.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
