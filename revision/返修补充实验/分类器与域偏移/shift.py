"""Descriptive ARM score and benign syscall shifts; run after compare.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "结果"


def save(records, name):
    pd.DataFrame(records).to_csv(OUT/name,encoding="utf-8-sig",index=False)


def main():
    meta = pd.read_parquet(ROOT/"返修实验"/"多模态"/"features.parquet")
    roles = pd.read_csv(ROOT/"返修实验"/"多模态"/"ARM全预算结果"/"固定队列.csv").set_index("Hash").role
    meta = meta.join(roles,on="Hash",validate="one_to_one")
    inv = pd.read_csv(ROOT/"返修数据核查"/"逐哈希样本清单.csv").set_index("原始Hash标识")
    fields = ["PCAP窗口数","SAR行数","STRACE行数"]
    meta = meta.join(inv[fields],on="Hash",validate="one_to_one")
    benign = meta[meta.MalwareFamily.eq("Benign") & meta.role.ne("target_development")].copy()
    calls = [c for c in benign if c.startswith("st_")]
    counts = np.expm1(benign[calls].to_numpy(np.float64)).round()
    totals = counts.sum(axis=1)
    freq = np.divide(counts,totals[:,None],out=np.zeros_like(counts),where=totals[:,None]>0)
    benign["sum_released_call_fields"] = totals
    activity,changes = [],[]
    for source_arch in ["any_source","MIPS","MIPSEL","X86"]:
        src = (benign.Arch.ne("ARM") if source_arch == "any_source" else benign.Arch.eq(source_arch)).to_numpy()
        arm = benign.Arch.eq("ARM").to_numpy()
        assert arm.sum()==1556 and src.any()
        for j,c in enumerate(calls):
            a,b = freq[arm,j],freq[src,j]
            u = mannwhitneyu(a,b,alternative="two-sided",method="asymptotic").statistic
            changes.append(dict(source=source_arch,feature=c,n_ARM=len(a),n_source=len(b),
                                ARM_median=np.median(a),source_median=np.median(b),ARM_mean=a.mean(),source_mean=b.mean(),
                                ARM_nonzero=np.mean(a>0),source_nonzero=np.mean(b>0),
                                rank_biserial_ARM_minus_source=2*u/(len(a)*len(b))-1))
        for field in [*fields,"sum_released_call_fields"]:
            a,b=benign.loc[arm,field],benign.loc[src,field]
            activity.append(dict(source=source_arch,feature=field,n_ARM=len(a),n_source=len(b),
                                 ARM_q25=a.quantile(.25),ARM_median=a.median(),ARM_q75=a.quantile(.75),
                                 source_q25=b.quantile(.25),source_median=b.median(),source_q75=b.quantile(.75)))
    save(activity,"良性活动量分布.csv")
    shifts=pd.DataFrame(changes).sort_values("rank_biserial_ARM_minus_source",key=abs,ascending=False,kind="stable")
    save(shifts,"逐调用相对频率效应.csv")
    records=[]
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.2),sharey=True,layout="constrained")
    for seed in range(42,52):
        src=pd.read_parquet(OUT/f"source_OOB_{seed}.parquet")
        arm=pd.read_parquet(OUT/f"ARM_{seed}.parquet").rename(columns={"RF":"score"})
        for group,df in [("Source (out-of-bag votes)",src),("ARM (held out)",arm)]:
            for cls in (0,1):
                scores=df.loc[df.y_true.eq(cls),"score"].to_numpy()
                q=np.quantile(scores,[.05,.25,.5,.75,.95])
                records.append(dict(seed=seed,domain=group,y_true=cls,n=len(scores),q05=q[0],q25=q[1],
                                    median=q[2],q75=q[3],q95=q[4],mean=scores.mean(),positive_rate=(scores>.5).mean()))
                if seed==42:
                    x=np.sort(scores)
                    axes[cls].step(x,np.arange(1,len(x)+1)/len(x),where="post",label=group,linewidth=1.8)
    for ax,title in zip(axes,["Benign binaries","Attack binaries"]):
        ax.axvline(.5,color=".5",linestyle=":",linewidth=1)
        ax.set(title=title,xlabel="Source RF attack score",xlim=(-.02,1.02),ylim=(-.03,1.03))
        ax.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("Cumulative fraction")
    axes[0].legend(fontsize=8,loc="lower right")
    fig.savefig(OUT/"源域与ARM分数分布.png",dpi=200)
    plt.close(fig)
    save(records,"源域与ARM分数分布.csv")


if __name__=="__main__":
    main()
