"""Plot the actually measured ARM budgets from the run-level result table.
python plot_arm.py arm_full/逐种子逐抽样结果.csv arm_full/ARM标签预算曲线.pdf
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=pd.read_csv(args.source)
    budgets=sorted(data.budget.unique())
    series=(("source","Source only","#52575b","D",0),
            ("calibrated","Threshold calibration","#247384","o",-.09),
            ("retrained","Retraining","#B35531","s",.09))
    fig,ax=plt.subplots(figsize=(7.5,4.2),layout="constrained")
    for key,label,color,mark,delta in series:
        part=data[data.method.eq(key)]
        stats=part.groupby("budget").macro_f1.agg(["mean","std"]).sort_index()
        locations=[budgets.index(b)+delta for b in stats.index]
        ax.errorbar(locations,stats["mean"],yerr=stats["std"],label=label,
                    fmt=mark+"-",color=color,linewidth=1.55,markersize=5.5,capsize=3)
    ax.set_xticks(np.arange(len(budgets)),[str(n) for n in budgets])
    ax.set_ylim(.38,1.025);ax.set_xlim(-.4,len(budgets)-.6)
    ax.set_xlabel("Labeled ARM samples");ax.set_ylabel("Macro-F1")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    ax.legend(loc="lower right",frameon=False)
    ax.set_title("ARM adaptation on a fixed target test set",loc="left",weight="bold",fontsize=13)
    fig.text(0.0,-.015,"Points show means; error bars show one standard deviation across runs.",fontsize=9)
    fig.savefig(args.output,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    main()
