"""Summarize and plot the fixed-protocol cross-architecture evaluation.
Run after cross_arch.py: python report_cross_arch.py
"""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARCHES=("ARM","MIPS","MIPSEL","X86")
MODES=("PCAP+SAR","STRACE","Fusion","PCAP+STRACE","PCAP","SAR")
PCTS=(0,.5,1,2,5,10)


def csv(df,path):
    df.to_csv(path,encoding="utf-8-sig",index=False)


def summarize(data,keys):
    rows=[]
    for group,x in data.groupby(keys,sort=False):
        group=(group,) if not isinstance(group,tuple) else group
        assert x.model_seed.nunique()==10
        n=x.n.unique()
        assert len(n)==1
        row=dict(zip(keys,group))
        row.update(test_n=int(n[0]),runs=len(x),model_seeds=x.model_seed.nunique(),
                   label_draws=x.loc[x.labeled>0,"draw_seed"].nunique())
        for name in ["macro_f1","attack_recall","benign_recall","mcc","fp","fn"]:
            seed_avgs=x.groupby("model_seed")[name].mean()
            row[name+"_mean"]=x[name].mean()
            row[name+"_sd_runs"]=x[name].std(ddof=1)
            row[name+"_sd_seed_means"]=seed_avgs.std(ddof=1)
            row[name+"_mean_within_seed_sd"]=x.groupby("model_seed")[name].std(ddof=1).mean() if row["label_draws"] else 0.
        rows.append(row)
    return pd.DataFrame(rows)


def check_predictions(base,metrics,split):
    expected={arch:set(rows.Hash) for arch,rows in split.loc[split.role.eq("target_test")].groupby("held_out")}
    for (arch,mode,seed),g in metrics.groupby(["held_out","modality","model_seed"]):
        scores=pd.read_parquet(base/"predictions"/arch/mode/f"seed_{seed}.parquet")
        assert scores.Hash.is_unique and (scores.Arch==arch).all() and set(scores.Hash)==expected[arch]
        assert set(g.score_column)==set(scores.columns)-{"Hash","Arch","MalwareFamily","y_true"}
        y=scores.y_true.to_numpy()
        assert np.array_equal(y,scores.MalwareFamily.ne("Benign").astype(int))
        for row in g.itertuples():
            pred=scores[row.score_column].to_numpy()>.5
            fp=int(np.sum(pred & (y==0))); fn=int(np.sum(~pred & (y==1)))
            tp=int(np.sum(pred & (y==1))); tn=int(np.sum(~pred & (y==0)))
            calc=.5*((2*tp)/(2*tp+fp+fn)+(2*tn)/(2*tn+fp+fn))
            assert len(y)==row.n and (tn,fp,fn,tp)==(row.tn,row.fp,row.fn,row.tp)
            assert np.isclose(calc,row.macro_f1,rtol=0,atol=1e-13)


def draw_curves(table,base):
    colors={"ARM":"#236B82","MIPS":"#A64B32","MIPSEL":"#72599B","X86":"#298463"}
    names={"ARM":"ARM","MIPS":"MIPS","MIPSEL":"MIPSEL","X86":"x86"}
    styles={"ARM":"-","MIPS":"--","MIPSEL":"-.","X86":":"}
    markers={"ARM":"o","MIPS":"s","MIPSEL":"^","X86":"D"}
    fig,axes=plt.subplots(1,2,figsize=(10.0,4.0),layout="constrained",gridspec_kw={"width_ratios":[1.1,1]})
    x=np.arange(len(PCTS))
    for j,ax in enumerate(axes):
        sub=table if j==0 else table[table.held_out!="ARM"]
        for arch,g in sub.groupby("held_out",sort=False):
            g=g.sort_values("pct")
            mean=g.macro_f1_mean.to_numpy(); sd=g.macro_f1_sd_runs.to_numpy()
            offset={"ARM":-.10,"MIPS":-.035,"MIPSEL":.035,"X86":.10}[arch]
            ax.errorbar(x+offset,mean,yerr=sd,color=colors[arch],linestyle=styles[arch],marker=markers[arch],
                        markersize=4,capsize=2,linewidth=1.5,label=names[arch])
        if j==0: ax.set_ylim(0,1.015); ax.set_ylabel("Macro-F1");ax.set_title("All held-out architectures",loc="left")
        else:
            lo=(sub.macro_f1_mean-sub.macro_f1_sd_runs).min()
            d=max(.0015,1-lo)
            ax.set_ylim(max(0,1-1.15*d),1+d*.12)
            ax.set_title("Detail of non-ARM transfer",loc="left")
            ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        ax.set_xticks(x,["0","0.5","1","2","5","10"]);ax.set_xlabel("Nominal labeled target share (%)")
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(loc="lower right",ncol=2,frameon=False)
    for ext in ("pdf","png"):fig.savefig(base/f"Fig2_four_architectures.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)


def draw_modes(table,base):
    g=table.loc[table.pct.eq(0)].set_index("modality").loc[list(MODES)].reset_index()
    scores=g.macro_f1_mean.to_numpy(); sd=g.macro_f1_sd_runs.to_numpy()
    fig,ax=plt.subplots(figsize=(6.4,3.65),layout="constrained")
    y=np.arange(len(g))
    ax.barh(y,scores,height=.58,color="#3A798B")
    ax.errorbar(scores,y,xerr=sd,fmt="none",color="#152D37",capsize=3,linewidth=1.2)
    ax.set_yticks(y,list(g.modality));ax.invert_yaxis();ax.set_xlim(0,1)
    ax.set_xlabel("Held-out ARM macro-F1");ax.grid(axis="x",alpha=.18)
    ax.set_axisbelow(True);ax.spines[["top","right"]].set_visible(False)
    for ext in ("pdf","png"):fig.savefig(base/f"Fig3_ARM_modalities.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)


def create(base):
    data=pd.read_csv(base/"run_metrics.csv")
    assert len(data)==1020 and not data.duplicated(["held_out","modality","model_seed","draw_seed","pct"]).any()
    assert set(data.model_seed)==set(range(42,52))
    split=pd.read_csv(base/"split_by_target.csv")
    check_predictions(base,data,split)
    samples=pd.read_csv(base/"target_labels_by_draw.csv")
    for a,x in split.groupby("held_out"):
        assert x.Hash.is_unique and np.array_equal(x.role.ne("source_train"),x.Arch.eq(a))
        dev=set(x.loc[x.role.eq("target_development"),"Hash"])
        test=set(x.loc[x.role.eq("target_test"),"Hash"])
        assert dev.isdisjoint(test)
        for draw,g in samples.loc[samples.held_out.eq(a)].groupby("draw_seed"):
            prev=set()
            for n,sub in g.groupby("budget",sort=True):
                cur=set(sub.Hash)
                assert len(cur)==n and prev<cur<=dev
                prev=cur
    family=pd.read_csv(base/"arm_family_by_seed.csv")
    check=data.query("held_out=='ARM' and modality=='Fusion' and pct==0").set_index("model_seed")
    for s,g in family.groupby("model_seed"):
        assert g.test_n.sum()==check.loc[s,"n"] and g.errors.sum()==check.loc[s,"fp"]+check.loc[s,"fn"]
    selected=family.loc[family.model_seed==42]
    means=family.groupby("family").errors.agg(["mean","std"]).reset_index()
    t11=selected.merge(means,on="family").rename(columns={"errors":"errors_seed42","mean":"errors_mean10","std":"errors_sd10"})
    t11["error_rate_seed42"]=t11.errors_seed42/t11.test_n
    t11["error_rate_mean10"]=t11.errors_mean10/t11.test_n
    t11=t11.sort_values(["error_type","test_n"],ascending=[True,False])
    csv(t11,base/"Table11_ARM_family_errors.csv")
    key=["held_out","modality","dims","pct","labeled"]
    loao=summarize(data.loc[data.modality.isin(["Fusion","PCAP"]) & data.pct.eq(0)],key)
    assert len(loao)==8
    csv(loao,base/"Table12_zero_shot_LOAO.csv")
    ablation=summarize(data.loc[data.held_out.eq("ARM") & data.pct.isin([0,.5,5])],key)
    assert len(ablation)==18
    csv(ablation,base/"Table13_ARM_modality_ablation.csv")
    curve=summarize(data.loc[data.modality.eq("Fusion")],key)
    assert len(curve)==24
    csv(curve,base/"Fig2_curve_data.csv")
    draw_curves(curve,base);draw_modes(ablation,base)
    summary_names=["Table11_ARM_family_errors.csv","Table12_zero_shot_LOAO.csv","Table13_ARM_modality_ablation.csv",
                   "Fig2_curve_data.csv","Fig2_four_architectures.pdf","Fig3_ARM_modalities.pdf","run_metrics.csv",
                   "arm_family_by_seed.csv","split_by_target.csv","target_labels_by_draw.csv","protocol.json"]
    def file_hash(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    files=sorted((base/"predictions").rglob("*.parquet"))
    manifest={"metric_rows":len(data),"targets":4,"source_only_seeds":10,"positive_budget_draws":3,
              "arm_fusion_rows_reused":160,"new_rf_fits":len(data)-160,"prediction_parts":len(files),
              "report_dependencies":{n:version(n) for n in ("numpy","pandas","pyarrow","matplotlib")},
              "rows_per_test_set":data.groupby("held_out").n.first().to_dict(),
              "programs":{p.name:file_hash(p) for p in (Path(__file__),Path(__file__).with_name("cross_arch.py"))},
              "tabular_and_pdf":{n:file_hash(base/n) for n in summary_names},
              "prediction_sha256":{p.relative_to(base).as_posix():file_hash(p) for p in files}}
    (base/"verification.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"results")
    create(ap.parse_args().results)
