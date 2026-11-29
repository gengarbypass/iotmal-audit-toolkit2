"""Independent WSL benign replay using explicit rolling deques and individual RF trees."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
DATA=HERE/"实测"
PRIMARY="model_union__keep_position"


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def explicit_vector(events, indices, vocab, keep_position):
    # This intentionally does not use the event's survival-weight formula.
    # Add the exact contents of each successive released 20-position window.
    queue=deque(maxlen=20)
    counts=Counter()
    for event in events:
        if event not in vocab and not keep_position:
            continue
        queue.append(event)
        counts.update(queue)
    raw=np.zeros(len(indices),dtype=np.float32)
    for name,index in indices.items():
        if name in vocab:
            raw[index]=counts[name]
    return np.log1p(raw)


def verify_proportion(scores,k,n):
    assert n>0 and scores["n"]==n and scores["false_positive"]==k
    bounds=binomtest(k,n).proportion_ci(confidence_level=.95,method="wilson")
    np.testing.assert_allclose([scores["fpr"],scores["wilson95_low"],scores["wilson95_high"]],
                               [k/n,bounds.low,bounds.high],atol=2e-14,rtol=0)


def verify():
    cfg=read_json(HERE/"frozen_model.json")
    protocol=read_json(DATA/"collection_protocol.json")
    result=read_json(HERE/"result.json")
    weights=HERE/"frozen_model.joblib"
    assert checksum(weights)==cfg["model_sha256"]==protocol["frozen_model_sha256"]==result["model_sha256"]
    assert datetime.fromisoformat(cfg["frozen_at_utc"])<datetime.fromisoformat(protocol["utc_before_collection"])
    assert all(checksum(DATA/name)==digest for name,digest in result["evidence_sha256"].items())
    assert checksum(HERE/"workloads.py")==protocol["workload_sha256"] and checksum(HERE/"collect.py")==protocol["collector_sha256"]
    model=joblib.load(weights)
    indices={col.removeprefix("st_Call_"):i for i,col in enumerate(cfg["feature_columns"])}
    x86=set(read_json(HERE/"格式核查"/"release_x86_vocabulary.json")["syscalls"])
    assert len(indices)==181 and len(x86)==132 and x86<=indices.keys()
    assert cfg["threshold"]==.5 and len(model.estimators_)==200 and list(model.classes_)==[0,1]
    manifest=pd.read_csv(DATA/"候选程序与包校验.csv",keep_default_na=False)
    assert len(manifest)==result["n_candidates"]
    selected=manifest[manifest.eligibility=="selected"]
    assert selected.sha256.is_unique and all(len(s)==64 for s in selected.sha256)
    assert selected.md5.str.len().eq(32).all() and selected.package.str.len().gt(0).all()
    assert selected.version.str.len().gt(0).all()
    log=pd.read_csv(DATA/"run_log.csv").set_index(["sha256","repeat"])
    events=defaultdict(list); pids=defaultdict(set)
    with gzip.open(DATA/"ordered_events.tsv.gz","rt",encoding="utf8",newline="") as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            key=row["sha256"],int(row["repeat"])
            assert int(row["event"])==len(events[key])+1 and row["syscall"]
            events[key].append(row["syscall"])
            pids[key].add(int(row["process"]))
    keys={(s,rep) for s in selected.sha256 for rep in (1,2,3)}
    assert keys==set(log.index)==set(events) and log.index.is_unique
    saved=pd.read_csv(HERE/"per_run_scores.csv").set_index(["sha256","repeat","variant"])
    assert saved.index.is_unique
    variables=["model_union__keep_position","model_union__drop","release_x86__keep_position","release_x86__drop"]
    vectors=[]; runs=[]; valid={}; cover=Counter()
    for key in sorted(keys):
        row=log.loc[key]
        names=events[key]
        assert len(names)==row.n_events and len(pids[key])==row.n_processes
        valid[key]=bool(row.returncode==0 and row.unparsed==0 and len(names))
        for label in variables:
            vocab=set(indices) if label.startswith("model_union") else x86
            run_key=(*key,label)
            vectors.append(explicit_vector(names,indices,vocab,label.endswith("keep_position")))
            runs.append(run_key)
            ref=saved.loc[run_key]
            assert ref.valid==valid[key] and ref.n_events==len(names) and ref.covered==sum(s in vocab for s in names)
            if key[1]==1 and valid[key]:
                cover[label]+=int(ref.covered)
    assert len(saved)==len(vectors) and set(saved.index)==set(runs)
    X=np.array(vectors)
    # Average the 200 tree leaf probabilities explicitly. Compare independently
    # with the strict threshold, sklearn's class decision, and the recorded scores.
    probabilities=np.mean([tree.predict_proba(X)[:,1] for tree in model.estimators_],axis=0)
    decisions=probabilities>cfg["threshold"]
    frozen_scores=saved.loc[runs]
    np.testing.assert_allclose(probabilities,frozen_scores.score,rtol=0,atol=2e-14)
    np.testing.assert_array_equal(decisions,frozen_scores.false_positive)
    np.testing.assert_array_equal(decisions,model.predict(X))
    independent={k:bool(p) for k,p in zip(runs,decisions)}
    primary_ids=sorted(s for s in selected.sha256 if valid[(s,1)])
    first_fp=sum(independent[(s,1,PRIMARY)] for s in primary_ids)
    first_events=sum(len(events[(s,1)]) for s in primary_ids)
    assert first_events==result["first_events"] and cover[PRIMARY]==result["first_mapped"]
    verify_proportion(result["primary"],first_fp,len(primary_ids))
    for variant in variables:
        fp=sum(independent[(s,1,variant)] for s in primary_ids)
        report=result["sensitivity"][variant]
        verify_proportion(report,fp,len(primary_ids))
        assert report["different_from_primary"]==sum(independent[(s,1,variant)]!=independent[(s,1,PRIMARY)] for s in primary_ids)
        np.testing.assert_allclose(report["event_coverage"],cover[variant]/first_events,rtol=0,atol=1e-14)
    primary_repeats={s:[independent[(s,rep,PRIMARY)] for rep in (1,2,3) if valid[(s,rep)]] for s in primary_ids}
    assert result["n_complete_triplicates"]==sum(len(v)==3 for v in primary_repeats.values())
    changed=sum(len(set(v))>1 for v in primary_repeats.values())
    assert changed==result["n_with_changed_decision"]
    assert sum(valid.values())==result["n_valid_runs"] and len(keys)==result["total_runs"]
    assert sum(map(len,events.values()))==result["total_events"]
    units=selected.set_index("sha256").loc[primary_ids]
    pkg=units.assign(fp=[independent[(s,1,PRIMARY)] for s in units.index]).groupby(["package","version"]).fp.agg(n="count",fp="sum")
    pd.testing.assert_frame_equal(pkg,pd.read_csv(HERE/"by_package.csv").set_index(["package","version"]).sort_index(),
                                  check_dtype=False)
    assert len(pkg)==result["n_packages"]
    ref=pd.read_parquet(HERE/"internal_reference_predictions.parquet")
    assert ref.Hash.is_unique and ref.MalwareFamily.eq("Benign").equals(ref.y_true.eq(0))
    np.testing.assert_array_equal(ref.frozen_score,ref.historical_score)
    np.testing.assert_array_equal(ref.frozen_score>cfg["threshold"],ref.frozen_pred)
    for domain in ("all","x86"):
        eligible=ref.MalwareFamily.eq("Benign")
        if domain=="x86":
            eligible &= ref.Arch.str.lower().eq("x86")
        verify_proportion(result["reference_"+domain],int(ref.loc[eligible,"frozen_pred"].sum()),int(eligible.sum()))
    summary={"algorithm":"Explicit 20-position deque and rowwise summation; no import of adapter.py or score.py. Predictions replayed from 200 individual tree probabilities.",
             "model_frozen_before_data":True,"model_sha256":checksum(weights),"verified_scenarios":len(variables),
             "valid_unique_primary_programs":len(primary_ids),"false_positive_primary":int(first_fp),"packages":len(pkg),
             "valid_runs":int(sum(valid.values())),"total_runs":len(keys),"scenario_specific_scores_checked":len(runs),
             "saved_score_max_abs_difference":float(np.max(np.abs(probabilities-frozen_scores.score.to_numpy()))),
             "repeated_program_decision_changes":int(changed),"confidence_interval":"independent SciPy two-sided Wilson check passed",
             "reference_x86_benign":result["reference_x86"]["n"],"reference_x86_false_positive":result["reference_x86"]["false_positive"],
             "event_count_all":result["total_events"],"first_mapped_181":int(cover[PRIMARY]),"first_events":first_events,
             "evidence_and_script_hashes_verified":True}
    (HERE/"verification.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    verify()
