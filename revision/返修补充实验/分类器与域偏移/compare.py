"""Table 17 and source-only transfer on the previously fixed ARM test set."""
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "返修实验" / "多模态"
OUT = HERE / "结果"
MODELS = ("RF", "LR", "HistGB", "MLP")


def estimator(kind, seed, oob=False):
    if kind == "RF":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed,
                                      n_jobs=2, oob_score=oob)
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000,
                                                                  random_state=seed))
    if kind == "HistGB":
        return HistGradientBoostingClassifier(random_state=seed)
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                                                          random_state=seed))


def metrics(y, score):
    pred = score > .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                macro_f1=f1_score(y, pred, average="macro"), attack_recall=tp/(tp+fn),
                benign_recall=tn/(tn+fp))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feature_path = BASE / "features.parquet"
    df = pd.read_parquet(feature_path).sort_values(["Arch", "Hash"], ignore_index=True)
    X = df.filter(regex="^(pc_|sa_|st_)").to_numpy(dtype=np.float32)
    y = df.MalwareFamily.ne("Benign").to_numpy(np.int8)
    assert X.shape == (17023, 332) and df.Hash.is_unique
    pool = np.arange(len(df))
    arm_base = BASE / "ARM全预算结果"
    roles = df[["Hash"]].merge(pd.read_csv(arm_base / "固定队列.csv")[["Hash", "role"]],
                               validate="one_to_one", on="Hash", how="left").role
    assert roles.notna().all()
    source = pool[roles.eq("source_train")]
    arm_test = pool[roles.eq("target_test")]
    assert (len(source), len(arm_test)) == (12231, 3834)
    stages = {}
    for seed in (42, 43, 44):
        stages[("ID", seed)] = train_test_split(pool, test_size=.2, random_state=seed, stratify=y)
    for seed in range(42, 52):
        stages[("ARM", seed)] = source, arm_test
    splits = []
    stats = []
    for (stage, seed), (train, test) in stages.items():
        assert not np.intersect1d(train, test).size
        if stage == "ID":
            splits.append(df[["Hash"]].assign(seed=seed, role=np.where(np.isin(pool,test),"test","train")))
        preds = df.iloc[test][["Hash","Arch","MalwareFamily"]].reset_index(drop=True).assign(y_true=y[test])
        for kind in MODELS:
            if kind == "LR" and stage == "ARM" and seed != 42:
                # lbfgs is deterministic for a fixed training order. Link its one actual fit.
                scores = pd.read_parquet(OUT / "ARM_42.parquet", columns=["Hash","LR"])
                assert scores.Hash.equals(preds.Hash)
                score = scores.LR.to_numpy()
                elapsed, nit, warn = 0., 0, "reused deterministic fixed-source fit seed 42"
            else:
                model = estimator(kind, seed, oob=(kind == "RF" and stage == "ARM"))
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(X[train], y[train])
                elapsed = time.perf_counter()-start
                nit = int(np.max(getattr(model[-1] if hasattr(model,"steps") else model,"n_iter_",0)))
                warn = " | ".join(str(w.message) for w in ws)
                score = model.predict_proba(X[test])[:,1]
                if kind == "RF" and stage == "ARM":
                    ref = pd.read_parquet(arm_base / "按模型种子" / f"predictions_{seed}.parquet")
                    lookup = ref.set_index("Hash").loc[preds.Hash, "source_-1_0"].to_numpy()
                    assert np.array_equal(lookup, score), "source-only predictions differ from the budget analysis"
                    oob = model.oob_decision_function_
                    assert np.allclose(oob.sum(axis=1),1)
                    df.iloc[train][["Hash","Arch","MalwareFamily"]].assign(y_true=y[train],score=oob[:,1]).to_parquet(
                        OUT / f"source_OOB_{seed}.parquet",index=False)
            assert np.isfinite(score).all()
            preds[kind] = score
            stats.append(dict(stage=stage, seed=seed, model=kind, n_train=len(train), fit_seconds=elapsed,
                              n_iter=nit, warning=warn, **metrics(y[test], score)))
        tmp = OUT / f"{stage}_{seed}.part"
        preds.to_parquet(tmp, index=False)
        tmp.replace(OUT / f"{stage}_{seed}.parquet")
        print(stage, seed, "complete", flush=True)
    pd.concat(splits,ignore_index=True).to_parquet(OUT/"ID_splits.parquet",index=False)
    stats = pd.DataFrame(stats)
    stats.to_csv(OUT/"逐模型结果.csv",index=False,encoding="utf-8-sig")
    summary = stats.groupby(["stage","model"])[["macro_f1","attack_recall","benign_recall","fp","fn"]].agg(["mean","std","min","max"])
    summary.columns = ["_".join(c) for c in summary]
    summary.to_csv(OUT/"表17及ARM分类器.csv",encoding="utf-8-sig")
    cfg = dict(features_sha256=hashlib.sha256(feature_path.read_bytes()).hexdigest(),
               versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),
               ID="80/20 stratified by binary label over distinct identifiers; split and model share seeds 42,43,44",
               ARM="fixed 12231 non-ARM train; 3834 target test; seeds 42..51 for stochastic fits, deterministic LR once",
               threshold="attack when p > .5; no target labels used in fitting or thresholding",
               source_RF_diagnostic="per-source-Hash OOB votes, compared with the RF full-ensemble ARM test scores",
               models={kind:str(estimator(kind,42)) for kind in MODELS})
    (OUT/"协议.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
