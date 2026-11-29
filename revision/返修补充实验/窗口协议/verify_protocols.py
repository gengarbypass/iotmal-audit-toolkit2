"""Independently verify all 24 primary table cells and checkpoint score replay."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
import torch

ROOT=Path(__file__).resolve().parent
PRIMARY=ROOT.parents[1]/"返修实验"/"窗口模型"
sys.dont_write_bytecode=True
sys.path.insert(0,str(PRIMARY))
from train_window import WindowModel


def main():
    ev=ROOT/"evaluation"
    flags=json.loads((ev/"verified_complete.json").read_text())
    frame=pd.read_csv(ev/"per_seed_metrics.csv")
    rows=frame[frame.cohort=="full"]
    assert len(rows)==24 and flags["runs"]==12
    xraw=np.load(PRIMARY/"cache"/"X.npy",mmap_mode="r")
    records=[]
    torch.set_num_threads(2)
    for (protocol,policy,seed),g in rows.groupby(["protocol","policy","model_seed"]):
        name=f"{protocol}_{policy}"
        d=PRIMARY/"run_seed42" if (name,seed)==("hash_attack",42) else ROOT/name/f"seed{seed}"
        tau=float(json.loads((d/"window_threshold.json").read_text())["window_threshold"])
        test=pd.read_parquet(d/"test_predictions.parquet")
        y=test.y_true.to_numpy()
        score=test.score.to_numpy(dtype=np.float64)
        p=score>=tau
        grouped=test.assign(hit=p.astype("int8")).groupby("Hash",sort=False,observed=True)
        b=grouped.agg(n=("hit","size"),positive=("hit","sum"),truth=("y_true","first"))
        pred=(10*b.positive >= 3*b.n).to_numpy()
        for level,truth,flag in (("window",y,p),("per_binary",b.truth.to_numpy(),pred)):
            line=g[g.level==level].iloc[0]
            tn,fp,fn,tp=confusion_matrix(truth,flag,labels=[0,1]).ravel()
            assert (tn,fp,fn,tp)==(line.tn,line.fp,line.fn,line.tp)
            assert np.isclose(f1_score(truth,flag,average="macro"),line.macro_f1,atol=1e-12,rtol=0)
            assert np.isclose(matthews_corrcoef(truth,flag),line.mcc,atol=1e-12,rtol=0)
        val=pd.read_parquet(d/"validation_predictions.parquet",columns=["score","y_true"])
        v=val.loc[val.y_true.eq(0),"score"].to_numpy(dtype=np.float64)
        k=len(v)//1000
        q=np.nextafter(np.partition(v, len(v)-k-1)[len(v)-k-1],np.inf)
        line=g[g.level=="window"].iloc[0]
        assert np.isclose(q,line.fpr_threshold,rtol=0,atol=1e-14)
        assert int((score[y==0]>=q).sum())==line.fpr_test_fp
        assert np.isclose((score[y==1]>=q).mean(),line.recall_at_fpr_budget,rtol=0,atol=1e-12)
        # Recover posterior scores from independent sample picks and the fitted scaler.
        subset=test.iloc[np.random.default_rng(20261129+int(seed)).choice(len(test),64,replace=False)]
        weights=torch.load(d/"best_model.pt",map_location="cpu",weights_only=True)
        net=WindowModel(); net.load_state_dict(weights["state_dict"]);net.eval()
        par=np.load(d/"standard_scaler.npz")
        features=xraw[subset.row_id.to_numpy()].copy()
        features-=par["mean"];features/=par["scale"]
        with torch.inference_mode():
            restored=net(torch.from_numpy(features)).sigmoid().numpy()
        err=float(np.max(np.abs(restored-subset.score.to_numpy())))
        assert err<2e-5
        records.append(dict(protocol=protocol,policy=policy,seed=int(seed),replay_n=64,max_error=err))
    paired=pd.read_csv(ev/"unknown_paired_deltas_per_seed.csv")
    assert len(paired)==36
    for _,block in paired.groupby(["protocol","level","model_seed"]):
        a=block.set_index("effect")
        for k in ("accuracy","macro_f1","mcc","attack_recall","benign_fpr"):
            assert np.isclose(a[k]["remove_Unknown_from_scoring_fixed_model"]+a[k]["retrain_without_Unknown_on_same_known_test"],
                              a[k]["total_policy_change"],atol=1e-12,rtol=0)
    qa=dict(cells_checked=len(rows),paired_contrasts_checked=len(paired),replay=records,
            sha256_table=hashlib.sha256((ev/"table4_summary.csv").read_bytes()).hexdigest(),
            sha256_pair=hashlib.sha256((ev/"unknown_paired_summary.csv").read_bytes()).hexdigest())
    (ev/"independent_check.json").write_text(json.dumps(qa,indent=2),encoding="utf-8")
    print(f"All {len(rows)} table cells verified. Max score replay discrepancy {max(r['max_error'] for r in records):.2e}.")


if __name__=="__main__":
    main()
