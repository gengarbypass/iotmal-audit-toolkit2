"""Draw the revised lightweight figures directly from the rerun outputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
MODELS=["selected_STRACE","all_STRACE","full_fusion"]
LABELS=["Selected STRACE","All STRACE","Full fusion"]
COLORS=["#00796B","#42789C","#555D70"]


def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(axis="both",labelsize=9)


def save(fig,path):
    fig.savefig(path,dpi=300,bbox_inches="tight",facecolor="white",pad_inches=.08)
    fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight",facecolor="white",pad_inches=.08)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=HERE/"结果")
    args=ap.parse_args(); root=args.results
    frame=pd.read_csv(root/"heldout_runs.csv")
    inner=pd.read_csv(root/"table16_inner_by_run.csv")
    chosen=pd.read_csv(root/"frozen_K_by_run.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.labelsize":10,"axes.titlesize":11,
                         "axes.edgecolor":"#777777","axes.axisbelow":True})
    fig,ax=plt.subplots(figsize=(5.2,2.55),layout="constrained")
    for i,mode in enumerate(MODELS):
        values=frame.loc[frame.configuration.eq(mode),"features"]
        median=float(values.median())
        ax.barh(i,median,color=COLORS[i],height=.46)
        bounds=[int(values.min()),int(values.max())]
        if bounds[0]!=bounds[1]:
            ax.hlines(i,*bounds,color="#1E2531",lw=1.6)
            ax.vlines(bounds,i-.095,i+.095,color="#1E2531",lw=1.4)
        text=f"{median:g}" if bounds[0]==bounds[1] else f"{median:g} ({bounds[0]}–{bounds[1]})"
        ax.text(max(bounds)+4,i,text,va="center",fontsize=9)
    ax.set_yticks(range(3),LABELS); ax.invert_yaxis()
    ax.set_xlabel("Number of input features")
    ax.set_xlim(0,max(frame.features)*1.15);ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    ax.grid(axis="x",color="#DFE5E8",lw=.7);style(ax);save(fig,root/"Fig4_feature_counts.png")

    fig,ax=plt.subplots(figsize=(5.3,2.7),layout="constrained")
    for i,mode in enumerate(MODELS):
        values=frame[frame.configuration.eq(mode)].sort_values(["model_seed","draw_seed"]).macro_f1.to_numpy()
        ax.scatter(values, i+np.linspace(-.11,.11,len(values)),color=COLORS[i],s=22,alpha=.64,edgecolors="none")
        ax.scatter([values.mean()],[i],marker="D",s=42,edgecolors="#18202C",facecolors="white",linewidths=1.2,zorder=5)
    data_min=frame.macro_f1.min();span=max(1-data_min,.0008)
    ax.set_xlim(max(0,data_min-.12*span),1+.07*span)
    ax.set_yticks(range(3),LABELS); ax.invert_yaxis()
    ax.set_xlabel("Held-out ARM macro-F1")
    ax.xaxis.set_major_locator(MaxNLocator(5)); ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.grid(axis="x",color="#DFE5E8",lw=.7);style(ax)
    fig.text(.5,-.045,"Points show nine model-seed and label-draw pairs. Diamonds show means.",ha="center",fontsize=7.5)
    save(fig,root/"Fig5_heldout_macro_F1.png")

    fig,ax=plt.subplots(figsize=(5.25,2.85),layout="constrained")
    ks=sorted(inner.K.unique())
    for _,one in inner.groupby(["model_seed","draw_seed"]):
        one=one.set_index("K").reindex(ks);ax.plot(np.arange(len(ks)),one.macro_f1,lw=.85,alpha=.36,color="#8292A0")
    mean=inner.groupby("K").macro_f1.mean().reindex(ks)
    ax.plot(np.arange(len(ks)),mean,marker="o",lw=1.8,markersize=4.5,color="#00796B",label="Mean of nine runs")
    ax.set_xticks(np.arange(len(ks)),[str(v) for v in ks]);ax.set_xlabel("Number of ranked STRACE features")
    ax.set_ylabel("ARM inner-validation macro-F1")
    if inner.macro_f1.eq(1.).all():
        ax.set_ylim(.9,1.008)
        ax.set_yticks([.9,.925,.95,.975,1.])
        ax.text(.5,.65,"All nine runs scored 1.000 at every K",ha="center",transform=ax.transAxes,fontsize=9)
    ax.grid(axis="y",color="#DFE5E8",lw=.7);ax.legend(frameon=False,fontsize=8,loc="lower right");style(ax)
    counts=chosen.K.value_counts().sort_index()
    footer=", ".join(f"K = {int(k)} in {int(n)} of 9 runs" for k,n in counts.items())
    fig.text(.5,-.045,"Inner validation selected "+footer+".",ha="center",fontsize=8)
    save(fig,root/"table16_inner_curve.png")


if __name__=="__main__":
    main()
