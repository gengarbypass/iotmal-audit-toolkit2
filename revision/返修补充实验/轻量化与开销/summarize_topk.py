"""Audit saved predictions, report per-file FPR/uncertainty, and summarize selection stability."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import f1_score

HERE=Path(__file__).resolve().parent
MULTI=HERE.parents[1]/"返修实验"/"多模态"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=HERE/"结果")
    ap.add_argument("--reference-arm",type=Path,default=MULTI/"ARM配对结果")
    args=ap.parse_args(); out=args.results
    runs=pd.read_csv(out/"heldout_runs.csv").set_index(["model_seed","draw_seed","configuration"])
    selected=pd.read_csv(out/"frozen_K_by_run.csv")
    inner=pd.read_parquet(out/"inner_target_oof.parquet")
    predictions=pd.read_parquet(out/"heldout_predictions.parquet")
    cohorts=pd.read_csv(args.reference_arm/"固定队列.csv")
    ids=set(cohorts.loc[cohorts.role.eq("target_test"),"Hash"])
    labels=pd.read_csv(args.reference_arm/"目标标签清单.csv")
    verify_probs=0
    for item in selected.itertuples(index=False):
        expected=set(labels.loc[labels.draw_seed.eq(item.draw_seed)&labels.budget.eq(24),"Hash"])
        group=inner[inner.model_seed.eq(item.model_seed)&inner.draw_seed.eq(item.draw_seed)]
        if set(group.Hash)!=expected or ids&expected or not group.groupby(["K","Hash"]).size().eq(1).all():
            raise ValueError("Inner evaluation ID leakage/incompleteness")
        scores={}
        for k,cv in group.groupby("K"):
            scores[k]=f1_score(cv.y_true,cv.attack_score>.5,average="macro")
        if len(scores)!=6 or min(scores,key=lambda k:(-scores[k],k))!=item.K:
            raise ValueError("Frozen K differs from independently scored inner predictions")
        reference=pd.read_parquet(args.reference_arm/"按模型种子"/f"predictions_{item.model_seed}.parquet")
        ref=reference.set_index("Hash")[f"retrained_{item.draw_seed}_24"]
        held=predictions[predictions.configuration.eq("full_fusion")&predictions.model_seed.eq(item.model_seed)&predictions.draw_seed.eq(item.draw_seed)].set_index("Hash")
        if not np.allclose(held.score,ref.loc[held.index],rtol=0,atol=1e-13):
            raise ValueError("Fusion benchmark disagrees with previous same-budget ARM run")
        verify_probs+=len(held)
    rates=[]
    for keys,part in predictions.groupby(["model_seed","draw_seed","configuration"],sort=True):
        if set(part.Hash)!=ids or len(part)!=len(ids):
            raise ValueError("Different test IDs across configurations or repeated identifiers")
        y=part.y_true.to_numpy()
        p=part.score.to_numpy()>.5
        fp=int(((y==0)&p).sum());fn=int(((y==1)&~p).sum());n=int((y==0).sum())
        stored=runs.loc[keys]
        if fp!=stored.fp or fn!=stored.fn or not np.isclose(f1_score(y,p,average="macro"),stored.macro_f1):
            raise ValueError("Stored metrics do not reconstruct from heldout scores")
        rates.append({"model_seed":keys[0],"draw_seed":keys[1],"configuration":keys[2],"K":stored.features,
                      "test_ids":len(y),"benign_test_ids":n,"fp":fp,"per_file_fpr":fp/n,
                      "fpr_l95_exact":beta.ppf(.025,fp,n-fp+1) if fp else 0,
                      "fpr_u95_exact":beta.ppf(.975,fp+1,n-fp) if fp<n else 1,
                      "zero_fp_u95_one_sided":-math.expm1(math.log(.05)/n) if fp==0 else np.nan})
    pd.DataFrame(rates).to_csv(out/"per_file_fpr.csv",encoding="utf-8-sig",index=False)
    stab=pd.read_csv(out/"feature_stability.csv")
    features=pd.read_csv(out/"selected_features.csv")
    sets=[set(g.feature) for _,g in features.groupby(["model_seed","draw_seed"])]
    spec={"unique_paired_runs":len(selected),"inner_candidate_rows_checked":len(inner),"untouched_within_this_selection_heldout_ids":len(ids),
          "original_fusion_scores_confirmed":verify_probs,"heldout_prediction_rows_verified":len(predictions),
          "selected_k_counts":{str(k):int(v) for k,v in selected.K.value_counts().sort_index().items()},
          "feature_intersection_over_all_runs":sorted(set.intersection(*sets)),"union_feature_count":len(set.union(*sets)),
          "pairwise_jaccard_min":float(stab.jaccard.min()),"pairwise_jaccard_median":float(stab.jaccard.median()),
          "pairwise_jaccard_max":float(stab.jaccard.max()),
          "interpretation":"Per-file FPR bounds assume independent benign IDs for each fixed fit. Shared test IDs are not pooled across nine fits; fit/label-draw dispersion is also reported separately."}
    (out/"selection_and_validation_checks.json").write_text(json.dumps(spec,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(spec,ensure_ascii=False))


if __name__=="__main__":
    main()
