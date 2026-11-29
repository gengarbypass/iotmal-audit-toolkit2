"""Fresh-process operational profiles for the same three frozen ARM models."""
import argparse
import json
import os
import pickle
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from run_topk import HERE, MULTI, inputs, forest


def measured(proc, fn):
    start_rss = proc.memory_info().rss
    stop = threading.Event()
    sample = [start_rss]
    def monitor():
        while not stop.wait(.005):
            sample.append(proc.memory_info().rss)
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        watcher.join()
    sample.append(proc.memory_info().rss)
    return result, elapsed, start_rss / 2**20, max(sample) / 2**20


def worker(mode, args):
    seed, draw = 42, 71
    df, y, src, test, samples, full, st = inputs(args.features,args.cohort,args.draws)
    selected=pd.read_csv(args.results/"selected_features.csv")
    one=selected[selected.model_seed.eq(seed)&selected.draw_seed.eq(draw)]
    cols=full if mode=="full_fusion" else st
    if mode=="selected_STRACE":
        keep=set(one.feature)
        cols=[c for c in cols if c in keep]
        if not len(cols)==len(keep)==one.K.iloc[0]:
            raise ValueError("Frozen K or features disagree")
    train=np.r_[src,samples[draw]]
    x=df[cols].to_numpy(dtype=np.float32)
    xtrain=np.ascontiguousarray(x[train])
    xval=np.ascontiguousarray(x[test])
    del x,df
    proc=psutil.Process()
    model, fit, baseline, peak=measured(proc, lambda:forest(seed,args.jobs).fit(xtrain,y[train]))
    # Uniform single-worker inference keeps the per-file API measurement free of
    # repeated thread-pool startup. The training worker count is recorded separately.
    model.n_jobs=1
    # A warm-up below keeps first-predict startup outside repetition statistics.
    warm_score=model.predict_proba(xval)[:,1]
    truth=pd.read_parquet(args.results/"heldout_predictions.parquet",
             filters=[("model_seed","=",seed),("draw_seed","=",draw),("configuration","=",mode)])
    if not np.array_equal(warm_score, truth.score.to_numpy()):
        # Parallel forest reductions occasionally differ by floating-point summation order.
        if not np.allclose(warm_score,truth.score.to_numpy(),atol=1e-14,rtol=0):
            raise ValueError("Timed estimator did not reproduce the frozen predictions")
    def inference():
        bat=[]
        for _ in range(7):
            t=time.perf_counter_ns()
            model.predict_proba(xval)
            bat.append((time.perf_counter_ns()-t)/1e6)
        single=[]
        for ix in np.linspace(0,len(test)-1,num=31,dtype=int):
            t=time.perf_counter_ns()
            model.predict_proba(xval[ix:ix+1])
            single.append((time.perf_counter_ns()-t)/1e6)
        return bat,single
    (batch,single),_,infer_base,infer_peak=measured(proc,inference)
    return {"configuration":mode,"model_seed":seed,"draw_seed":draw,"target_labels":24,"features":len(cols),
            "train_ids":len(train),"test_ids":len(test),"fit_s":fit,
            "fit_rss_before_mib":baseline,"fit_rss_peak_mib":peak,"fit_rss_peak_minus_before_mib":peak-baseline,
            "inference_rss_before_mib":infer_base,"inference_rss_peak_mib":infer_peak,
            "predict_single_median_ms":float(np.median(single)),"predict_single_p95_ms":float(np.percentile(single,95)),
            "predict_batch_median_ms":float(np.median(batch)),"batch_ms_per_id":float(np.median(batch)/len(test)),
            "serialized_rf_bytes_uncompressed":len(pickle.dumps(model,protocol=5)),
            "single_call_ms":single,"batch_call_ms":batch}


def cpu_name():
    if sys.platform=="win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key,"ProcessorNameString")[0]
        except OSError:
            pass
    return platform.processor() or platform.machine()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features",type=Path,default=MULTI/"features.parquet")
    ap.add_argument("--cohort",type=Path,default=MULTI/"ARM配对结果"/"固定队列.csv")
    ap.add_argument("--draws",type=Path,default=MULTI/"ARM配对结果"/"目标标签清单.csv")
    ap.add_argument("--results",type=Path,default=HERE/"结果")
    ap.add_argument("--jobs",type=int,default=2)
    ap.add_argument("--worker",choices=["full_fusion","all_STRACE","selected_STRACE"])
    args=ap.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker,args),ensure_ascii=True))
        return
    rows=[]; repetitions=[]
    configs=["full_fusion","all_STRACE","selected_STRACE"]
    for trial in range(3):
        for k in range(3):
            mode=configs[(trial+k)%3]
            cmd=[sys.executable,str(Path(__file__)),"--worker",mode,"--jobs",str(args.jobs),
                 "--features",str(args.features),"--cohort",str(args.cohort),"--draws",str(args.draws),"--results",str(args.results)]
            env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            child=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",env=env)
            if child.returncode: raise RuntimeError(child.stderr)
            out=json.loads(child.stdout)
            for field in ["single_call_ms","batch_call_ms"]:
                for i,timing in enumerate(out.pop(field),1):
                    repetitions.append({"configuration":mode,"trial":trial+1,"call_type":field,"call_index":i,"ms":timing})
            out["trial"]=trial+1
            rows.append(out)
            print(trial+1,mode,round(out["fit_s"],3),round(out["fit_rss_peak_mib"],1),flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(args.results/"model_cost_runs.csv",encoding="utf-8-sig",index=False)
    pd.DataFrame(repetitions).to_csv(args.results/"model_latency_calls.csv",encoding="utf-8-sig",index=False)
    cols=["features","fit_s","fit_rss_peak_mib","fit_rss_peak_minus_before_mib","inference_rss_peak_mib",
          "predict_single_median_ms","predict_single_p95_ms","predict_batch_median_ms","batch_ms_per_id",
          "serialized_rf_bytes_uncompressed"]
    summary=frame.groupby("configuration",as_index=False)[cols].median()
    summary.to_csv(args.results/"model_cost_medians.csv",index=False,encoding="utf-8-sig")
    protocol={"CPU":cpu_name(),"logical_cpus":os.cpu_count(),"system_ram_gib":psutil.virtual_memory().total/2**30,
              "platform":platform.platform(),"forest_fit_jobs":args.jobs,"forest_inference_jobs":1,"model_seed":42,"draw_seed":71,
              "trials_per_configuration":3,"inference":"fresh Python process per fit; one full-batch warmup. Separately time seven 3834-ID full-batch predict_proba calls and 31 independently issued single-ID calls. Table summarizes medians across three trials. No concurrent user workload isolation; cache and CPU frequency uncontrolled.",
              "RSS":"fresh worker's resident set sampled every 5 ms during each operation, including preloaded data and libraries; also publish fit peak minus immediately preceding baseline. Sampled peaks are lower bounds on instantaneous working-set peaks.",
              "scope":"fit times include final estimator only. Ranking and nested tuning are separate offline tasks. Inference uses preaggregated feature vectors. Selected feature count alone does not establish collection-cost savings."}
    (args.results/"model_cost_protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
