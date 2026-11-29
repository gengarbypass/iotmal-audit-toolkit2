"""Supplementary protocol runs on the frozen PCAP feature cache; all outputs are new.

python run_protocols.py --jobs 2 --threads 3
Input: ../../返修实验/窗口模型/cache. Source-ID split is the existing revision split.
Row protocol has the same 80/20 seed-42 stratified outer split as revision Table 3,
then a 1/8 stratified validation split of development windows (seed 43).
Unknown exclusion filters these fixed assignments before fitting/tuning/scoring.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
PRIMARY = BASE.parents[1] / "返修实验" / "窗口模型"
CACHE = PRIMARY / "cache"
GROUPS = ("train", "validation", "test")
PROTOCOLS = ("hash_exclude", "row_attack", "row_exclude", "hash_attack")
SEEDS = (42, 43, 44)
REFERENCE = PRIMARY / "run_seed42"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_file():
    target = BASE / "row_random_split.npy"
    stamp = BASE / "row_random_split.json"
    if target.exists() and stamp.exists():
        doc = json.loads(stamp.read_text(encoding="utf-8"))
        if digest(target) != doc["split_sha256"] or digest(CACHE/"manifest.json") != doc["cache_manifest_sha256"]:
            raise RuntimeError("Existing row split or inputs have changed")
        return target
    y = pd.read_parquet(CACHE/"meta.parquet", columns=["y_true"]).y_true.to_numpy()
    index = np.arange(len(y),dtype=np.int32)
    dev, te = train_test_split(index, test_size=.2, random_state=42, stratify=y)
    tr, va = train_test_split(dev, test_size=.125, random_state=43, stratify=y[dev])
    role = np.full(len(y), 255, dtype=np.uint8)
    for code, ids in enumerate((tr, va, te)):
        role[ids] = code
    assert np.all(role <= 2)
    temp = target.with_suffix(".tmp.npy")
    np.save(temp, role)
    temp.replace(target)
    stamp.write_text(json.dumps(dict(cache_manifest_sha256=digest(CACHE/"manifest.json"),
        split_sha256=digest(target), protocol="row_random", stratify="binary label, Unknown=attack",
        test_seed=42, validation_seed=43, role_codes=dict(enumerate(GROUPS)),
        counts=np.bincount(role).tolist()),indent=2), encoding="utf-8")
    return target


def train_one(protocol, seed, nthreads, epochs):
    import torch
    from torch import nn
    from sklearn.preprocessing import StandardScaler
    # Import only the previously tested model and the numeric helper functions.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PRIMARY))
    from train_window import (WindowModel, balanced_ids, seed_everything, evaluate_loss, choose_threshold,
                              predict, save_checkpoint, put_json)
    rowfile = BASE/"row_random_split.npy"
    window_split, policy = protocol.split("_")
    out = BASE / protocol / f"seed{seed}"
    out.mkdir(parents=True,exist_ok=True)
    seed_everything(seed,nthreads)
    manifest = json.loads((CACHE/"manifest.json").read_text(encoding="utf-8"))
    X = np.load(CACHE/"X.npy", mmap_mode="r", allow_pickle=False)
    meta = pd.read_parquet(CACHE/"meta.parquet",columns=["Hash","Arch","MalwareFamily","y_true","split"])
    y=meta.y_true.to_numpy(dtype=np.int64)
    assert len(y)==len(X) and len(manifest["feature_names"])==X.shape[1]==37
    unknown=meta.MalwareFamily.str.lower().eq("unknown").to_numpy(dtype=bool)
    if window_split=="row":
        roles=np.load(rowfile,allow_pickle=False)
    else:
        roles=pd.Categorical(meta.split,categories=GROUPS).codes
    assert len(roles)==len(y) and np.all((roles>=0)&(roles<3))
    keep=~unknown if policy=="exclude" else np.ones(len(y),bool)
    ids={k:np.flatnonzero((roles==i)&keep) for i,k in enumerate(GROUPS)}
    if window_split=="hash":
        assert meta.groupby("Hash",observed=True)["split"].nunique().eq(1).all()
    tr=balanced_ids(ids["train"],y,seed)
    va=balanced_ids(ids["validation"],y,seed+1)
    config=dict(protocol=protocol, unknown_policy=policy, seed=seed,threads=nthreads,epochs=epochs,
                batch=512, cache_manifest_sha256=digest(CACHE/"manifest.json"),
                reference_training_code_sha256=digest(PRIMARY/"train_window.py"),
                row_split_sha256=digest(rowfile) if window_split=="row" else None,
                hash_split_input=str((CACHE/"manifest.json").name),torch=str(torch.__version__),
                feature_names=manifest["feature_names"],class_counts={k:np.bincount(y[v]).tolist() for k,v in ids.items()},
                train_balanced=len(tr),validation_balanced=len(va), selected_train_seed=seed,
                selected_validation_seed=seed+1, threshold_grid="same as published; balanced validation",
                group_protocol="sample-ID-disjoint" if window_split=="hash" else "window-random; sample IDs may span sets",
                standardization="fit on balanced training windows",optimizer="Adam(lr=0.001,eps=1e-7)",
                training="same 97,537-trainable-parameter FP32 PyTorch model, loss and callbacks as primary seed 42")
    token=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config["run_id"]=token
    config_path=out/"training_config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise RuntimeError(f"{out} belongs to a different experiment")
    put_json(config_path,config)
    complete=out/"complete.json"
    if complete.exists():
        if json.loads(complete.read_text())["run_id"]!=token:
            raise RuntimeError("Completed run ID mismatch")
        return
    np.savez_compressed(out/"balanced_row_ids.npz",train=tr,validation=va)
    scaler=StandardScaler(copy=False)
    xt=torch.from_numpy(scaler.fit_transform(X[tr]))
    yt=torch.from_numpy(y[tr].astype("float32"))
    xv=torch.from_numpy(scaler.transform(X[va],copy=False))
    yv=torch.from_numpy(y[va].astype("float32"))
    np.savez(out/"standard_scaler.npz",mean=scaler.mean_,scale=scaler.scale_)
    net=WindowModel()
    optim=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.001,eps=1e-7)
    best=lr_best=float("inf")
    stalled=lr_wait=best_epoch=0
    best_state=None
    history=[]
    last=out/"checkpoint.pt"
    if last.exists():
        st=torch.load(last,map_location="cpu",weights_only=True)
        if st["run_id"]!=token: raise RuntimeError("Invalid checkpoint")
        net.load_state_dict(st["network"]); optim.load_state_dict(st["optim"])
        torch.set_rng_state(st["rng"])
        history,best,lr_best,stalled,lr_wait,best_epoch,best_state=[st[k] for k in
            ("history","best","lr_best","stalled","lr_wait","best_epoch","best_state")]
    for epoch in range(len(history)+1,epochs+1):
        if stalled>=5: break
        begin=time.perf_counter()
        net.train()
        total=torch.zeros(())
        lr=optim.param_groups[0]["lr"]
        for ib in torch.randperm(len(tr)).split(512):
            optim.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(net(xt[ib]),yt[ib])
            loss.backward(); optim.step()
            total+=loss.detach()*len(ib)
        valid=evaluate_loss(net,xv,yv,1024)
        learn=float(total.item()/len(tr))
        if not np.isfinite(valid) or not np.isfinite(learn):raise FloatingPointError("Non-finite epoch")
        if valid<best:
            best,best_epoch,stalled=valid,epoch,0
            best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
        else:stalled+=1
        if valid<lr_best-1e-4:lr_best,lr_wait=valid,0
        else:
            lr_wait+=1
            if lr_wait>=3:
                optim.param_groups[0]["lr"]=max(1e-5,lr*.5);lr_wait=0
        history.append(dict(epoch=epoch,training_loss=learn,validation_loss=valid,lr=lr,seconds=time.perf_counter()-begin))
        save_checkpoint(last,dict(run_id=token,network=net.state_dict(),optim=optim.state_dict(),rng=torch.get_rng_state(),
            history=history,best=best,lr_best=lr_best,stalled=stalled,lr_wait=lr_wait,best_epoch=best_epoch,best_state=best_state))
        put_json(out/"history.json",history)
        print(f"{protocol} seed {seed} epoch {epoch}: train={learn:.5f}, val={valid:.5f}, {history[-1]['seconds']:.1f}s",flush=True)
    net.load_state_dict(best_state)
    save_checkpoint(out/"best_model.pt",dict(run_id=token,state_dict=best_state,best_epoch=best_epoch,input_features=manifest['feature_names']))
    del xt,yt,xv,yv
    for part in ("validation","test"):
        chosen_ids=ids[part]
        prob=predict(net,X,scaler,chosen_ids,1024,torch.device("cpu"))
        if part=="validation":
            idx=np.searchsorted(chosen_ids,va)
            assert np.array_equal(chosen_ids[idx],va)
            chosen,sweep=choose_threshold(prob[idx],y[va])
            tau=chosen["threshold"]
            put_json(out/"window_threshold.json",dict(run_id=token,window_threshold=tau,best_epoch=best_epoch,
                     selection="macro-F1 on balanced validation windows only",metrics=chosen))
            sweep.to_csv(out/"threshold_sweep.csv",index=False)
        frame=meta.iloc[chosen_ids][["Hash","Arch","MalwareFamily","y_true"]].copy()
        frame["split"]=part
        frame.insert(0,"row_id",chosen_ids); frame["score"]=prob
        target=out/(part+"_predictions.parquet")
        temp=target.with_suffix(".tmp.parquet")
        frame.to_parquet(temp,index=False,compression="zstd"); temp.replace(target)
    put_json(complete,dict(run_id=token,window_threshold=tau,completed_epochs=len(history),best_epoch=best_epoch,
                           seconds=sum(x["seconds"] for x in history)))


@contextmanager
def run_lock(directory):
    """Lock this run only; kernel releases locks automatically if a worker exits."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"worker.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell()==0:
            stream.write(b"1"); stream.flush()
        stream.seek(0)
        if os.name=="nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError as exc:
                    if exc.errno not in (11,13,36): raise
                    time.sleep(5)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX)
        yield


def launch(args):
    if args.worker:
        directory=BASE/args.worker/f"seed{args.seed}"
        with run_lock(directory):
            train_one(args.worker,args.seed,args.threads,args.epochs)
        return
    split_file()
    tasks=[(p,s) for s in args.seeds for p in PROTOCOLS if (p,s)!=("hash_attack",42)]
    def invoke(task):
        protocol,seed=task
        directory=BASE/protocol/f"seed{seed}"
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/"runtime.log").open("a",encoding="utf-8") as stream:
            cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"--worker",protocol,
                 "--seed",str(seed),"--threads",str(args.threads),"--epochs",str(args.epochs)]
            print("Starting",protocol,seed,flush=True)
            subprocess.run(cmd,check=True,stdout=stream,stderr=subprocess.STDOUT)
            print("Completed",protocol,seed,flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(invoke,tasks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    parser.add_argument("--worker",choices=PROTOCOLS)
    parser.add_argument("--seed",type=int,default=42)
    launch(parser.parse_args())
