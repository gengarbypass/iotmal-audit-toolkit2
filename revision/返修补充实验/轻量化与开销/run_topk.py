"""Nested target-domain K selection and fixed ARM holdout evaluation.

Run: python run_topk.py --jobs 2
Requires the complete feature matrix plus the earlier ARM cohort and 24-label draws.
"""
import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MULTI = ROOT / "返修实验" / "多模态"
sys.path.insert(0, str(MULTI))
from run_multimodal import forest, measures

CANDIDATES = (10, 20, 30, 50, 100, 181)
MODEL_SEEDS = (42, 43, 44)
DRAW_SEEDS = (71, 72, 73)
INNER_SEED = 842


def save_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(features, cohort, draws):
    frame = pd.read_parquet(features).sort_values(["Arch", "Hash"], ignore_index=True)
    frame["Arch"] = frame.Arch.str.upper()
    roles = pd.read_csv(cohort).set_index("Hash")
    if not frame.Hash.is_unique or not roles.index.is_unique or set(frame.Hash) != set(roles.index):
        raise ValueError("Inconsistent feature/cohort IDs")
    roles = roles.loc[frame.Hash]
    if not np.array_equal(roles.Arch.str.upper(), frame.Arch) or not np.array_equal(roles.MalwareFamily, frame.MalwareFamily):
        raise ValueError("Cohort metadata mismatch")
    valid_roles = {"source_train", "target_test", "target_development"}
    if set(roles.role) != valid_roles or not np.array_equal(roles.role.eq("source_train"), frame.Arch.ne("ARM")):
        raise ValueError("Expected ARM as target and every non-ARM row as source")
    source = np.flatnonzero(roles.role.eq("source_train"))
    test = np.flatnonzero(roles.role.eq("target_test"))
    dev = set(np.flatnonzero(roles.role.eq("target_development")))
    y = frame.MalwareFamily.ne("Benign").to_numpy(dtype=np.int8)
    sample = pd.read_csv(draws)
    idx = pd.Index(frame.Hash)
    chosen = {}
    for draw_seed in DRAW_SEEDS:
        labels = sample[sample.draw_seed.eq(draw_seed) & sample.budget.eq(24)]
        ids = idx.get_indexer(labels.Hash)
        if len(ids) != 24 or len(set(ids)) != 24 or not set(ids).issubset(dev):
            raise ValueError(f"Invalid ARM target labels in draw {draw_seed}")
        if not np.array_equal(y[ids], labels.y_true) or not np.array_equal(frame.MalwareFamily.iloc[ids], labels.family):
            raise ValueError("Stored draw labels disagree")
        chosen[draw_seed] = ids
    all_cols = [k for k in frame if k.startswith(("st_", "pc_", "sa_"))]
    st_cols = [k for k in all_cols if k.startswith("st_")]
    if len(all_cols) != 332 or len(st_cols) != max(CANDIDATES) or frame.MalwareFamily.eq("Unknown").any():
        raise ValueError("Unexpected input schema/cohort")
    return frame, y, source, test, chosen, all_cols, st_cols


def top_columns(model, k):
    # Preserve source order when fitting the reduced input. Stable ties in importance
    # use that order, so K=all is identical to the selector's original full-ST model.
    ranked = np.argsort(-model.feature_importances_, kind="stable")
    return np.sort(ranked[:k])


def select(features, cohort, draws, output, jobs):
    frame, y, src, _, sampled, _, st_cols = inputs(features, cohort, draws)
    x = frame[st_cols].to_numpy(dtype=np.float32)
    inner_metrics, choices, oof, ranking = [], [], [], []
    cfg = {"features_sha256":file_hash(features), "cohort_sha256":file_hash(cohort),
           "draws_sha256":file_hash(draws),"selection_script_sha256":file_hash(Path(__file__)),
           "model_seeds":MODEL_SEEDS,"target_draw_seeds":DRAW_SEEDS,"candidate_K":CANDIDATES,
           "budget":24,"target_pool_size":int(frame.Arch.eq("ARM").sum()),"source_ids":len(src),
           "protocol":"3-fold stratified validation within the 24 ARM labels only (sixteen train, eight validation per fold); every fold adds all source IDs to inner training. Rank by 200-tree RF importance on inner training only. Select maximum pooled 24-ID validation macro-F1 per model seed/draw, tie -> smallest K. Refit ranking on source + all 24 labels only after K is frozen. The shared ARM test set previously supported other analyses, and is an internal holdout.",
           "inner_split_seed":INNER_SEED,"forest_trees":200,"class_weight":"balanced","attack_if":"score > .5",
           "target_iid_interpretation":"Repeated seeds/draws reuse the same target test set; SD is descriptive, not a population confidence interval.",
           "python":platform.python_version(),"sklearn":sklearn.__version__}
    (output/"protocol.json").write_text(json.dumps(cfg, indent=2,ensure_ascii=False),encoding="utf-8")
    for seed, draw in itertools.product(MODEL_SEEDS, DRAW_SEEDS):
        target = sampled[draw]
        pred_by_k = {k:np.full(len(target), np.nan) for k in CANDIDATES}
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=INNER_SEED)
        for fold, (tr, va) in enumerate(folds.split(target, y[target]), 1):
            train = np.r_[src, target[tr]]
            valid = target[va]
            assert not np.intersect1d(train, valid).size
            ranker = forest(seed, jobs).fit(x[train], y[train])
            ranked = np.argsort(-ranker.feature_importances_, kind="stable")
            for rank, col in enumerate(ranked, 1):
                ranking.append((seed, draw, fold, rank, st_cols[col], ranker.feature_importances_[col]))
            for k in CANDIDATES:
                cols = top_columns(ranker, k)
                model = ranker if k == len(st_cols) else forest(seed, jobs).fit(x[np.ix_(train, cols)], y[train])
                scores = model.predict_proba(x[np.ix_(valid, cols)])[:,1]
                pred_by_k[k][va] = scores
                for i, score in zip(valid, scores):
                    oof.append((seed, draw, k, fold, frame.Hash.iat[i], int(y[i]), float(score)))
        scores = {}
        for k, pred in pred_by_k.items():
            if not np.isfinite(pred).all():
                raise ValueError("Missing out-of-fold target predictions")
            metrics = measures(y[target], pred > .5)
            scores[k] = metrics["macro_f1"]
            inner_metrics.append({"model_seed":seed,"draw_seed":draw,"budget":len(target),
                                  "validation_ids":len(target),"K":k, **metrics})
        picked = min(CANDIDATES, key=lambda k:(-scores[k],k))
        choices.append({"model_seed":seed,"draw_seed":draw,"K":picked,
                        "pooled_inner_macro_f1":scores[picked],"labeled_target_ids":len(target),
                        "target_benign":int((y[target]==0).sum()),"target_attack":int(y[target].sum())})
        print(f"inner seed {seed} draw {draw} K={picked} F1={scores[picked]:.6f}",flush=True)
    ic = pd.DataFrame(inner_metrics)
    save_csv(ic, output/"table16_inner_by_run.csv")
    cols = ["model_seed","draw_seed","K","inner_valid_fold","Hash","y_true","attack_score"]
    pd.DataFrame(oof, columns=cols).to_parquet(output/"inner_target_oof.parquet",index=False)
    pd.DataFrame(ranking,columns=["model_seed","draw_seed","fold","rank","feature","importance"]).to_parquet(output/"inner_fold_rankings.parquet",index=False)
    agg = ic.groupby("K",as_index=False).agg(inner_macro_f1_mean=("macro_f1","mean"),inner_macro_f1_sd=("macro_f1","std"),
                   inner_benign_recall_mean=("benign_recall","mean"),inner_fn_mean=("fn","mean"),run_count=("model_seed","size"))
    agg["times_selected"] = agg.K.map(pd.DataFrame(choices).K.value_counts()).fillna(0).astype(int)
    save_csv(agg,output/"table16_inner_validation.csv")
    save_csv(choices,output/"frozen_K_by_run.csv")


def evaluate(features, cohort, draws, output, jobs):
    cfg = json.loads((output/"protocol.json").read_text(encoding="utf-8"))
    for path, key in [(features,"features_sha256"),(cohort,"cohort_sha256"),(draws,"draws_sha256"),(Path(__file__),"selection_script_sha256")]:
        if file_hash(path) != cfg[key]:
            raise ValueError("Frozen selection input/code changed")
    choices = pd.read_csv(output/"frozen_K_by_run.csv")
    if set(zip(choices.model_seed,choices.draw_seed)) != set(itertools.product(MODEL_SEEDS,DRAW_SEEDS)) or len(choices)!=9:
        raise ValueError("All nine K decisions must be frozen before outer evaluation")
    frame, y, src, test, sampled, all_cols, st_cols = inputs(features, cohort, draws)
    x = frame[st_cols].to_numpy(dtype=np.float32)
    fusion = frame[all_cols].to_numpy(dtype=np.float32)
    runs, lists, preds = [], [], []
    saved = {}
    for row in choices.itertuples(index=False):
        seed, draw, k = row.model_seed, row.draw_seed, row.K
        train = np.r_[src, sampled[draw]]
        assert not np.intersect1d(train, test).size
        start = time.perf_counter()
        ranker = forest(seed,jobs).fit(x[train], y[train])
        rank_time = time.perf_counter() - start
        cols = top_columns(ranker, k)
        chosen_set = {st_cols[i] for i in cols}
        saved[seed, draw] = chosen_set
        for rank, i in enumerate(np.argsort(-ranker.feature_importances_,kind="stable")[:k],1):
            lists.append((seed, draw, k, rank, st_cols[i], ranker.feature_importances_[i]))
        for label, mat, subset in [("selected_STRACE",x,cols),("all_STRACE",x,np.arange(x.shape[1])),
                                  ("full_fusion",fusion,np.arange(fusion.shape[1]))]:
            train_x = mat[np.ix_(train, subset)]
            test_x = mat[np.ix_(test, subset)]
            if label=="all_STRACE" or (label=="selected_STRACE" and k==x.shape[1]):
                model, fit_time = ranker, rank_time
            else:
                start = time.perf_counter()
                model = forest(seed,jobs).fit(train_x,y[train])
                fit_time = time.perf_counter()-start
            start = time.perf_counter()
            score = model.predict_proba(test_x)[:,1]
            elapsed = time.perf_counter()-start
            m = measures(y[test],score>.5)
            runs.append({"model_seed":seed,"draw_seed":draw,"configuration":label,"features":len(subset),
                         "budget":24,"source_ids":len(src),"test_ids":len(test),"fit_seconds":fit_time,
                         "batch_predict_seconds":elapsed, **m})
            preds.append(pd.DataFrame({"model_seed":seed,"draw_seed":draw,"configuration":label,"features":len(subset),
                                       "Hash":frame.Hash.to_numpy()[test],"y_true":y[test],"score":score}))
    run_frame = pd.DataFrame(runs)
    save_csv(run_frame,output/"heldout_runs.csv")
    save_csv(pd.DataFrame(lists,columns=["model_seed","draw_seed","K","rank","feature","importance"]),
             output/"selected_features.csv")
    pd.concat(preds,ignore_index=True).to_parquet(output/"heldout_predictions.parquet",index=False,compression="zstd")
    stable=[]
    for (s1,f1),(s2,f2) in itertools.combinations(saved.items(),2):
        stable.append({"model_seed_a":s1[0],"draw_a":s1[1],"model_seed_b":s2[0],"draw_b":s2[1],
                       "K_a":len(f1),"K_b":len(f2),"common_features":len(f1&f2),"jaccard":len(f1&f2)/len(f1|f2)})
    save_csv(stable,output/"feature_stability.csv")
    aggregate=run_frame.groupby("configuration",as_index=False).agg(
        features_min=("features","min"),features_max=("features","max"),features_median=("features","median"),
        macro_f1_mean=("macro_f1","mean"),macro_f1_sd=("macro_f1","std"),min_macro_f1=("macro_f1","min"),
        max_macro_f1=("macro_f1","max"),benign_recall_mean=("benign_recall","mean"),
        attack_recall_mean=("attack_recall","mean"),fp_mean=("fp","mean"),fn_mean=("fn","mean"))
    save_csv(aggregate,output/"table16_heldout_summary.csv")
    print(aggregate.to_string(index=False),flush=True)


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features",type=Path,default=MULTI/"features.parquet")
    p.add_argument("--cohort",type=Path,default=MULTI/"ARM配对结果"/"固定队列.csv")
    p.add_argument("--draws",type=Path,default=MULTI/"ARM配对结果"/"目标标签清单.csv")
    p.add_argument("--output",type=Path,default=HERE/"结果")
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--phase",choices=["all","select","test"],default="all")
    return p.parse_args()


if __name__=="__main__":
    args=arguments()
    args.output.mkdir(exist_ok=True,parents=True)
    if args.phase in {"all","select"}:
        select(args.features,args.cohort,args.draws,args.output,args.jobs)
    if args.phase in {"all","test"}:
        evaluate(args.features,args.cohort,args.draws,args.output,args.jobs)
