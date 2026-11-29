"""Offline replay: read the saved ordered WSL events and apply the frozen forest unchanged."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"格式核查"))
from adapter import coverage,encode

VARIANTS=(("model_union","keep_position"),("model_union","drop"),
          ("release_x86","keep_position"),("release_x86","drop"))
PRIMARY="model_union__keep_position"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def proportion(k,n):
    if not n: raise ValueError("A positive denominator is required")
    p=k/n
    z=norm.ppf(.975); adjust=1+z*z/n
    center=(p+z*z/(2*n))/adjust
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/adjust
    return dict(n=int(n),false_positive=int(k),fpr=float(p),
                wilson95_low=0. if k==0 else float(center-half),
                wilson95_high=1. if k==n else float(center+half))


def score(output, destination):
    trial=json.loads((output/"collection_protocol.json").read_text(encoding="utf8"))
    frozen=json.loads((HERE/"frozen_model.json").read_text(encoding="utf8"))
    assert datetime.fromisoformat(frozen["frozen_at_utc"])<datetime.fromisoformat(trial["utc_before_collection"])
    weights=HERE/"frozen_model.joblib"
    assert sha(weights)==frozen["model_sha256"]==trial["frozen_model_sha256"]
    assert sha(HERE/"workloads.py")==trial["workload_sha256"] and sha(HERE/"collect.py")==trial["collector_sha256"]
    forest=joblib.load(weights); cols=frozen["feature_columns"]; tau=frozen["threshold"]
    assert len(cols)==forest.n_features_in_==181 and tau==.5 and list(forest.classes_)==[0,1]
    manifest=pd.read_csv(output/"候选程序与包校验.csv")
    eligible=manifest[manifest.eligibility.eq("selected")].copy()
    assert eligible.sha256.is_unique and eligible.package.notna().all()
    log=pd.read_csv(output/"run_log.csv")
    ev=pd.read_csv(output/"ordered_events.tsv.gz",sep="\t",keep_default_na=False)
    evgroups=ev.groupby(["sha256","repeat"],sort=False)
    assert not log.duplicated(["sha256","repeat"]).any() and set(eligible.sha256)==set(log.sha256)
    assert set(log.repeat)=={1,2,3} and log.groupby("sha256").size().eq(3).all()
    parent=HERE.parents[1]
    known=pd.read_csv(parent/"返修数据核查"/"返修版哈希划分.csv",usecols=["Hash"])
    assert not set(eligible.sha256).intersection(known.Hash.str.lower())
    vectors=[]; rows=[]; missing=Counter()
    for rec in log.itertuples():
        g=evgroups.get_group((rec.sha256,rec.repeat))
        names=g.syscall.tolist()
        assert len(g)==rec.n_events and np.array_equal(g.event,np.arange(1,len(g)+1))
        assert g.process.nunique()==rec.n_processes and rec.unparsed==0
        for vocab,unknown in VARIANTS:
            info=coverage(names,cols,vocabulary=vocab)
            if rec.repeat==1 and rec.returncode==0 and (vocab,unknown)==VARIANTS[0]:
                missing.update(info["unmapped_by_name"])
            vectors.append(encode(names,cols,vocabulary=vocab,unknown=unknown))
            rows.append(dict(name=rec.name,sha256=rec.sha256,repeat=rec.repeat,variant=vocab+"__"+unknown,
                             n_events=len(names),covered=info["mapped"],coverage=info["mapped"]/len(names),
                             valid=bool(rec.returncode==0 and rec.unparsed==0),n_processes=rec.n_processes))
    x=np.stack(vectors)
    assert np.isfinite(x).all() and x.dtype==np.float32
    p=forest.predict_proba(x)[:,1]
    frame=pd.DataFrame(rows).assign(score=p,false_positive=p>tau)
    np.testing.assert_array_equal(forest.predict(x),frame.false_positive.to_numpy(dtype=int))
    destination.mkdir(parents=True,exist_ok=True)
    frame.to_csv(destination/"per_run_scores.csv",index=False,encoding="utf-8-sig")
    first=frame[frame.repeat.eq(1)&frame.valid]
    prim=first[first.variant.eq(PRIMARY)]
    unit=eligible.merge(prim,on=["sha256","name"],how="inner",validate="one_to_one")
    assert unit.sha256.is_unique
    sensitivity={}
    for variant,group in first.groupby("variant"):
        assert set(group.sha256)==set(unit.sha256)
        sensitivity[variant]={**proportion(group.false_positive.sum(),len(group)),
                              "different_from_primary":int((group.set_index("sha256").false_positive.reindex(prim.sha256).to_numpy()!=prim.false_positive.to_numpy()).sum()),
                              "event_coverage":float(group.covered.sum()/group.n_events.sum())}
    allprim=frame[frame.variant.eq(PRIMARY)&frame.valid]
    repeats=allprim.pivot(index="sha256",columns="repeat",values="false_positive")
    unit["successful_repeats"]=unit.sha256.map(repeats.count(axis=1))
    unit["distinct_decisions"]=unit.sha256.map(repeats.nunique(axis=1))
    unit.to_csv(destination/"per_program.csv",index=False,encoding="utf-8-sig")
    bypackage=(unit.groupby(["package","version"]).agg(n=("sha256","size"),fp=("false_positive","sum")).reset_index())
    bypackage.to_csv(destination/"by_package.csv",index=False,encoding="utf-8-sig")
    old=pd.read_csv(HERE/"internal_reference_fpr.csv").set_index("scope")
    getref=lambda row: proportion(int(old.loc[row,"false_positives"]),int(old.loc[row,"benign_files"]))
    sd=allprim.groupby("sha256").score.agg(["min","max"])
    results=dict(primary=proportion(prim.false_positive.sum(),len(prim)),variant=PRIMARY,
                 reference_x86=getref("x86"),reference_all=getref("all"),decision="attack score > 0.5",
                 n_candidates=len(manifest),eligibility=manifest.eligibility.value_counts().to_dict(),
                 n_packages=int(unit.package.nunique()),n_valid_runs=int(allprim.shape[0]),total_runs=len(log),
                 total_events=len(ev),n_with_changed_decision=int((unit.distinct_decisions>1).sum()),
                 n_complete_triplicates=int(repeats.count(axis=1).eq(3).sum()),
                 max_score_range=float((sd["max"]-sd["min"]).max()),first_events=int(prim.n_events.sum()),
                 first_mapped=int(prim.covered.sum()),first_event_coverage=float(prim.covered.sum()/prim.n_events.sum()),
                 first_missing_calls=dict(missing.most_common()),false_positive_names=prim.loc[prim.false_positive,"name"].tolist(),
                 first_score_range=[float(prim.score.min()),float(prim.score.max())],
                 first_score_median=float(prim.score.median()),sensitivity=sensitivity,
                 n_hashes_shared_with_release=0,model_sha256=sha(weights),
                 evidence_sha256={n:sha(output/n) for n in ["候选程序与包校验.csv","run_log.csv","ordered_events.tsv.gz","collection_protocol.json"]},
                 original_domain="Published x86 subset, different executables/workloads, not paired with WSL; no causal attribution",
                 uncertainty="Two-sided 95% Wilson interval per unique benign executable, repeat 1 only. Convenience sample; programs can share packages and libraries.",
                 setting=trial["ubuntu"]+", "+trial["platform"])
    (destination/"result.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps({k:results[k] for k in ["primary","n_packages","total_runs","n_with_changed_decision","first_event_coverage","sensitivity"]},ensure_ascii=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collection",type=Path,default=HERE/"实测")
    cli.add_argument("--output",type=Path,default=HERE)
    args=cli.parse_args()
    score(args.collection,args.output)
