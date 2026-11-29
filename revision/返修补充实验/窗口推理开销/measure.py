"""Measure CPU latency from one file's released window features through its q=.30 decision."""
import json
import platform
import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

HERE=Path(__file__).resolve().parent
WINDOW=HERE.parents[1]/"返修实验"/"窗口模型"


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run=WINDOW/"run_seed42"
    net=runpy.run_path(str(WINDOW/"train_window.py"))["WindowModel"]()
    net.load_state_dict(torch.load(run/"best_model.pt",map_location="cpu",weights_only=True)["state_dict"])
    net.eval()
    threshold=json.loads((run/"window_threshold.json").read_text())["window_threshold"]
    with np.load(run/"standard_scaler.npz") as state:
        mean,scale=state["mean"],state["scale"]
    windows=np.load(WINDOW/"cache"/"X.npy",mmap_mode="r")
    ref=pd.read_parquet(run/"test_predictions.parquet",columns=["Hash","row_id","score"])
    counts=ref.groupby("Hash",sort=True).size()
    rng=np.random.default_rng(942)
    chosen=rng.choice(counts.index.to_numpy(),size=256,replace=False)
    selected=ref[ref.Hash.isin(chosen)]
    groups={name:g for name,g in selected.groupby("Hash")}
    log=[]
    proc=psutil.Process()
    start_rss=proc.memory_info().rss
    with torch.inference_mode():
        net(torch.zeros(32,37))
        for repeat in range(3):
            for name in rng.permutation(chosen):
                group=groups[name]
                rows=group.row_id.to_numpy()
                # Released feature block for one file is supplied to the timed call, excluding disk read/group lookup.
                payload=windows[rows].copy()
                start=time.perf_counter_ns()
                payload-=mean
                payload/=scale
                score=np.concatenate([net(torch.from_numpy(payload[i:i+1024])).sigmoid().numpy()
                                      for i in range(0,len(payload),1024)])
                # Explicit float64 comparisons reproduce the stored report's treatment of the threshold.
                vote=int((score.astype(float)>=threshold).sum())
                alerted=(10*vote>=3*len(score))
                elapsed=time.perf_counter_ns()-start
                expected=int((group.score.to_numpy(dtype=float)>=threshold).sum())
                assert (10*expected>=3*len(score))==alerted
                log.append(dict(repeat=repeat+1,Hash=name,n_windows=len(score),elapsed_ms=elapsed/1e6,
                                rss_mib=proc.memory_info().rss/2**20,alerted=bool(alerted),
                                max_abs_score_diff=float(np.max(np.abs(score-group.score.to_numpy())))))
    results=pd.DataFrame(log)
    results.to_csv(HERE/"逐文件计时.csv",index=False,encoding="utf-8-sig")
    summary=[]
    for name,g in [("all",results),("1–30",results[results.n_windows<=30]),
                   ("31–100",results[results.n_windows.between(31,100)]),(">100",results[results.n_windows>100])]:
        if len(g):
            summary.append(dict(windows=name,n_unique_files=g.Hash.nunique(),n_calls=len(g),
                                median_ms=g.elapsed_ms.median(),p95_ms=g.elapsed_ms.quantile(.95),
                                median_windows=g.n_windows.median(),max_windows=g.n_windows.max()))
    pd.DataFrame(summary).to_csv(HERE/"文件级网络推理开销.csv",index=False,encoding="utf-8-sig")
    spec=dict(runtime=platform.platform(),torch=torch.__version__,cpu_threads=1,natural_test_files=4055,
              sample="256 uniformly sampled test IDs without replacement, seed 942, 3 shuffled passes",
              timing="memory-resident per-file window values to standardized tensor, CPU inference in batches up to 1024, threshold and q=.30 aggregation; lookup, I/O, live capture and feature engineering excluded",
              cache="one 32-window warm-up; host shared with training, no latency guarantee",
              start_rss_mib=start_rss/2**20,largest_post_call_rss_mib=results.rss_mib.max(),
              max_abs_score_diff=results.max_abs_score_diff.max(),all_file_decisions_match=True)
    (HERE/"协议.json").write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
