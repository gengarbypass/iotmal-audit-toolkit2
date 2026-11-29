"""Focal-loss sensitivity on the frozen sample-ID split, retaining BCE for early stopping.

Public reference: https://github.com/gengarbypass/iotmal-audit-toolkit2/blob/ac4eb87a2a501c1ddccdf4fcd398e2109b81c97a/toolkit/binary_cnn_bilstm_attention_v3.py
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

HERE = Path(__file__).resolve().parent


class WindowModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(32, eps=1e-3, momentum=0.01)
        self.conv2 = nn.Conv1d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(64, eps=1e-3, momentum=0.01)
        self.pool = nn.MaxPool1d(2, ceil_mode=True)
        self.rnn = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(128, 128)
        self.query = nn.Linear(128, 1, bias=False)
        self.hidden = nn.Linear(128, 64)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(64, 1)
        for m in (self.conv1, self.conv2, self.attn, self.query, self.hidden, self.out):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        for name, param in self.rnn.named_parameters():
            if name.startswith("weight_ih"):
                nn.init.xavier_uniform_(param)
            elif name.startswith("weight_hh"):
                nn.init.orthogonal_(param)
            else:
                nn.init.zeros_(param)
                if name.startswith("bias_ih"):
                    with torch.no_grad():
                        param[64:128].fill_(1)
                else:
                    # Keras has one trainable bias per direction.
                    param.requires_grad_(False)

    def forward(self, features):
        signal = features.unsqueeze(1)
        signal = self.pool(self.bn1(self.conv1(signal).relu()))
        signal = self.pool(self.bn2(self.conv2(signal).relu()))
        seq, _ = self.rnn(signal.transpose(1, 2).contiguous())
        attention = self.query(self.attn(seq).tanh()).softmax(dim=1)
        context = (seq * attention).sum(dim=1)
        return self.out(self.drop(self.hidden(context).relu())).flatten()


def benchmark():
    torch.set_num_interop_threads(1)
    for threads in (1, 2, 4, 8):
        torch.set_num_threads(threads)
        torch.manual_seed(42)
        net = WindowModel()
        optim = torch.optim.Adam((p for p in net.parameters() if p.requires_grad), lr=1e-3, eps=1e-7)
        X = torch.randn(512, 37)
        y = torch.randint(0, 2, (512,)).float()
        timings = []
        for step in range(12):
            start = time.perf_counter()
            optim.zero_grad(set_to_none=True)
            nn.functional.binary_cross_entropy_with_logits(net(X), y).backward()
            optim.step()
            if step >= 3:
                timings.append(time.perf_counter()-start)
        print(f"threads={threads} median_seconds_per_training_batch={np.median(timings):.4f} "
              f"trainable={sum(p.numel() for p in net.parameters() if p.requires_grad)}", flush=True)

def put_json(path, values):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    os.replace(temp, path)


def save_checkpoint(path, checkpoint):
    temp = path.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    os.replace(temp, path)


def balanced_ids(indices, labels, seed):
    classes = [indices[labels[indices] == label] for label in (0, 1)]
    n = min(len(x) for x in classes)
    if n < 1:
        raise ValueError("Training and validation must each contain both classes")
    # Separate RNG from order shuffling and parameter initialization.
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(x, n, replace=False) for x in classes]))


def evaluate_loss(model, X, y, batch):
    model.eval()
    total = torch.zeros((), device=X.device)
    with torch.inference_mode():
        for lo in range(0, len(y), batch):
            scores = model(X[lo:lo+batch])
            total += nn.functional.binary_cross_entropy_with_logits(scores, y[lo:lo+batch], reduction="sum")
    return float(total.item() / len(y))


def choose_threshold(scores, labels):
    # Match the published candidate grid and its ordered tie breakers.
    grid = [i/100 for i in range(5, 20)] + [i/100 for i in range(20, 96, 5)]
    rows = []
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    for threshold in grid:
        pos = scores >= threshold
        tp = int(np.sum(pos & labels)); tn = int(np.sum(~pos & ~labels))
        fp = int(np.sum(pos & ~labels)); fn = int(np.sum(~pos & labels))
        f1a = 2*tp/max(1, 2*tp+fp+fn)
        f1b = 2*tn/max(1, 2*tn+fp+fn)
        product = (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
        rows.append(dict(threshold=threshold, macro_f1=(f1a+f1b)/2,
                         mcc=(tp*tn-fp*fn)/math.sqrt(product) if product else 0.,
                         benign_precision=tn/max(1,tn+fn), attack_recall=tp/max(1,tp+fn)))
    best = max(rows, key=lambda x:(x["macro_f1"], x["mcc"], x["benign_precision"],
                                   x["attack_recall"], -x["threshold"]))
    return best, pd.DataFrame(rows)


def predict(model, X, scaler, ids, batch, device):
    model.eval()
    out = np.empty(len(ids), dtype=np.float32)
    with torch.inference_mode():
        for lo in range(0, len(ids), batch):
            features = scaler.transform(X[ids[lo:lo+batch]], copy=False)
            raw = model(torch.from_numpy(features).to(device)).sigmoid()
            out[lo:lo+batch] = raw.cpu().numpy()
    if not np.isfinite(out).all() or np.std(out) == 0.:
        raise RuntimeError("Non-finite or constant predicted probabilities")
    return out


def seed_everything(seed, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def train(args):
    from importlib.metadata import version
    seed_everything(args.seed, args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA build of PyTorch and an available GPU are required for --device cuda")
    out = args.out or (HERE / f"run_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    cache_manifest = args.cache / "manifest.json"
    manifest = json.loads(cache_manifest.read_text(encoding="utf-8-sig"))
    features = manifest["feature_names"]
    X = np.load(args.cache/"X.npy", mmap_mode="r", allow_pickle=False)
    meta = pd.read_parquet(args.cache/"meta.parquet",columns=["Hash","Arch","MalwareFamily","y_true","split"])
    if X.shape != (len(meta),len(features)) or len(features)!=37 or X.dtype!=np.float32:
        raise ValueError(f"Unexpected cache feature geometry {X.shape}, {X.dtype}")
    if meta["Hash"].isna().any() or meta.groupby("Hash",observed=True)["split"].nunique().max()!=1:
        raise ValueError("Missing sample IDs or sample-ID overlap across groups")
    y = meta["y_true"].to_numpy(dtype=np.int64)
    if not np.array_equal(y,(meta["MalwareFamily"].str.strip().str.lower()!="benign").astype("int64")):
        raise ValueError("Unexpected labels; Unknown must be counted as attack in this experiment")
    split_ids = {k:np.flatnonzero(meta["split"].to_numpy()==k) for k in ("train","validation","test")}
    if sum(map(len,split_ids.values())) != len(X) or any(len(v)==0 for v in split_ids.values()):
        raise ValueError("Incomplete split metadata")
    tr = balanced_ids(split_ids["train"], y, args.seed)
    va = balanced_ids(split_ids["validation"], y, args.seed+1)
    import pyarrow
    config = dict(seed=args.seed, backend=str(device), threads=args.threads, batch=args.batch,
                  epochs=args.epochs, lr=1e-3, loss="symmetric focal loss, gamma=2; equal-count window sampling",
                  train_balance_seed=args.seed, validation_balance_seed=args.seed+1,
                  feature_names=features, selected_train=len(tr), selected_validation=len(va),
                  split_counts={k:len(v) for k,v in split_ids.items()}, unknown_policy="attack",
                  selected_train_class_counts=np.bincount(y[tr]).tolist(),
                  selected_validation_class_counts=np.bincount(y[va]).tolist(),
                  scaling="StandardScaler fit on selected balanced training windows only",
                  early_stopping="minimum BCE on balanced validation rows, patience=5",
                  lr_schedule="3 validations without improvement exceeding 0.0001, halve lr (floor 1e-5)",
                  cache_manifest_sha256=hashlib.sha256(cache_manifest.read_bytes()).hexdigest(),
                  train_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_commit="ac4eb87a2a501c1ddccdf4fcd398e2109b81c97a",
                  python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                  pandas=pd.__version__,pyarrow=pyarrow.__version__,sklearn=version("scikit-learn"),
                  model="PyTorch reimplementation, float32. Conv1D-ReLU-BN-same max pool twice, 10 steps; BiLSTM and additive attention. Keras and PyTorch stochastic kernels differ.")
    config_id = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config["run_id"] = config_id
    cfgfile = out/"training_config.json"; last = out/"checkpoint.pt"
    if cfgfile.exists():
        old = json.loads(cfgfile.read_text(encoding="utf-8"))
        if old != config:
            raise RuntimeError("This output directory belongs to a different run. Use --out for a new run.")
        if not args.resume:
            raise RuntimeError("Run already exists. Use --resume or a fresh --out directory.")
    elif last.exists():
        raise RuntimeError("Checkpoint without its run configuration")
    put_json(cfgfile,config)
    np.savez_compressed(out/"balanced_row_ids.npz",train=tr,validation=va)
    train_X = X[tr]
    scaler = StandardScaler(copy=False)
    train_X = scaler.fit_transform(train_X)
    np.savez(out/"standard_scaler.npz",mean=scaler.mean_,scale=scaler.scale_,variance=scaler.var_)
    train_X = torch.from_numpy(train_X).to(device)
    train_y = torch.from_numpy(y[tr].astype(np.float32)).to(device)
    val_X = torch.from_numpy(scaler.transform(X[va],copy=False)).to(device)
    val_y = torch.from_numpy(y[va].astype(np.float32)).to(device)
    net = WindowModel().to(device)
    optim = torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.001,eps=1e-7)
    best, lr_best = float("inf"), float("inf")
    stale, lr_stale, best_epoch, start_epoch = 0,0,0,1
    best_weights=None
    history=[]
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["run_id"] != config_id:
            raise RuntimeError("Incompatible checkpoint")
        net.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        history = state["history"]
        start_epoch = state["epoch"]+1
        best,lr_best,stale,lr_stale,best_epoch = [state[k] for k in ("best","lr_best","stale","lr_stale","best_epoch")]
        best_weights=state["best_weights"]
        torch.set_rng_state(state["rng"])
        if device.type=="cuda": torch.cuda.set_rng_state_all(state["cuda_rng"])
    print(f"seed={args.seed}, device={device}, train={len(tr):,}, balanced_validation={len(va):,}, batch={args.batch}, threads={args.threads}", flush=True)
    for ep in range(start_epoch,args.epochs+1):
        if stale>=5: break
        start=time.perf_counter()
        net.train()
        order=torch.randperm(len(train_y),device=device)
        accum=torch.zeros((),device=device)
        lr_used=optim.param_groups[0]["lr"]
        for batch_no, ids in enumerate(order.split(args.batch),start=1):
            optim.zero_grad(set_to_none=True)
            per_example_bce=nn.functional.binary_cross_entropy_with_logits(
                net(train_X[ids]),train_y[ids],reduction="none")
            loss=((-torch.expm1(-per_example_bce)).square()*per_example_bce).mean()
            loss.backward(); optim.step()
            accum += loss.detach()*len(ids)
            if ep==1 and batch_no%200==0:
                print(f"epoch 1 batch {batch_no}/{math.ceil(len(tr)/args.batch)}, seconds={time.perf_counter()-start:.1f}",flush=True)
        val_loss=evaluate_loss(net,val_X,val_y,1024)
        train_loss=accum.item()/len(tr)
        if not math.isfinite(val_loss) or not math.isfinite(train_loss):
            raise RuntimeError("Non-finite loss, retained previous complete epoch")
        if val_loss<best:
            best, best_epoch, stale=val_loss, ep, 0
            best_weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:
            stale+=1
        if val_loss<lr_best-1e-4:
            lr_best, lr_stale=val_loss,0
        else:
            lr_stale+=1
            if lr_stale>=3:
                for group in optim.param_groups: group["lr"]=max(1e-5,group["lr"]*.5)
                lr_stale=0
        history.append(dict(epoch=ep,training_loss=train_loss,validation_loss=val_loss,
                            lr=lr_used,seconds=time.perf_counter()-start))
        state=dict(run_id=config_id,epoch=ep,model=net.state_dict(),optimizer=optim.state_dict(),
                   rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
                   history=history,best=best,best_epoch=best_epoch,lr_best=lr_best,stale=stale,lr_stale=lr_stale,
                   best_weights=best_weights)
        save_checkpoint(last,state)
        put_json(out/"history.json",history)
        print(f"epoch {ep:02d}/{args.epochs} train={train_loss:.6f} val={val_loss:.6f} best={best_epoch} time={history[-1]['seconds']:.1f}s",flush=True)
    if best_weights is None:
        raise RuntimeError("No fitted model")
    net.load_state_dict(best_weights)
    save_checkpoint(out/"best_model.pt",dict(run_id=config_id,state_dict=best_weights,best_epoch=best_epoch,
                                             input_features=features))
    del train_X,train_y,val_X,val_y
    for name in ("validation","test"):
        ids=split_ids[name]
        score=predict(net,X,scaler,ids,1024,device)
        if name=="validation":
            mask=np.searchsorted(ids,va)
            assert np.array_equal(ids[mask],va)
            chosen, sweep=choose_threshold(score[mask],y[va])
            sweep.to_csv(out/"threshold_sweep.csv",index=False)
            put_json(out/"window_threshold.json",dict(run_id=config_id,window_threshold=chosen["threshold"],
                     validation_policy="Seeded equal-count windows from held-out validation IDs. Maximize window macro-F1 on the published grid; break ties by MCC, benign precision, attack recall, then lower threshold.",
                     best_epoch=best_epoch,validation_selection_size=len(va),metrics=chosen))
        frame=meta.iloc[ids].copy()
        frame.insert(0,"row_id",ids)
        frame["score"]=score
        final=out/(name+"_predictions.parquet")
        temp=out/(name+".tmp.parquet")
        frame.to_parquet(temp,index=False,compression="zstd")
        os.replace(temp,final)
        print(f"saved {name}: {len(frame):,} full-distribution scores",flush=True)
    put_json(out/"complete.json",dict(run_id=config_id,best_epoch=best_epoch,completed_epochs=len(history),
             window_threshold=chosen["threshold"],trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
             keras_equivalent_total_with_bn_statistics=sum(p.numel() for p in net.parameters() if p.requires_grad)+192))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=HERE.parents[1]/"返修实验"/"窗口模型"/"cache")
    parser.add_argument("--out",type=Path,default=None)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--threads",type=int,default=8)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--batch",type=int,default=512)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--benchmark",action="store_true",help="Run a short CPU training-step timing test")
    args=parser.parse_args()
    if min(args.epochs,args.batch,args.threads)<1:
        parser.error("epochs, batch, and threads must be positive")
    if args.benchmark: benchmark()
    else: train(args)
