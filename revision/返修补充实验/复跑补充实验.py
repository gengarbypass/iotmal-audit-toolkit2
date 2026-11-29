"""Run the CPU analyses or verify completed archived results; execute in an extracted working copy."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WINDOW=ROOT/"返修实验"/"窗口模型"


def run(script,*args):
    command=[sys.executable,"-X","utf8","-u",str(script),*map(str,args)]
    subprocess.run(command,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,help="e.g. D:/CIC-YNU-IoTMal Dataset 2026")
    parser.add_argument("--stage",choices=["verify","window","architecture","topk","classifiers",
                                           "activity","extensions","dates","cost","wsl","all"],default="verify")
    args=parser.parse_args()
    if args.stage in ("window","activity","extensions","dates","cost","all") and args.dataset is None:
        parser.error("supply --dataset for raw data or regenerating the omitted window cache")
    def active(name):
        return args.stage in (name,"all")
    if args.stage in ("window","activity","extensions","cost","all"):
        run(WINDOW/"prepare_window.py","--dataset",args.dataset,"--split",ROOT/"返修数据核查"/"返修版哈希划分.csv",
            "--out",WINDOW/"cache")
    if active("window"):
        directory=HERE/"窗口协议"
        run(directory/"run_protocols.py")
        run(directory/"summarize_protocols.py")
        focal=HERE/"窗口损失敏感性"
        if not (focal/"run_seed42"/"complete.json").exists():
            run(focal/"train_focal.py","--device","cpu","--threads","8","--resume")
        run(focal/"compare_loss.py")
    if active("architecture"):
        run(HERE/"跨架构"/"cross_arch.py")
        run(HERE/"跨架构"/"report_cross_arch.py")
    if active("topk"):
        light=HERE/"轻量化与开销"
        run(light/"run_topk.py","--jobs","2")
        run(light/"summarize_topk.py")
        run(light/"plot_topk.py")
    if active("classifiers"):
        run(HERE/"分类器与域偏移"/"compare.py")
        run(HERE/"分类器与域偏移"/"shift.py")
    if active("activity"):
        run(HERE/"活动量匹配与标签冲突"/"check.py")
        run(HERE/"活动量匹配与标签冲突"/"profile_holdout.py")
    if active("extensions"):
        run(HERE/"无标签适配与留家族诊断"/"extensions.py")
    if active("dates"):
        run(HERE/"采集日期与短足迹"/"timing.py","--dataset",args.dataset)
        run(HERE/"采集日期与短足迹"/"dates.py")
    if active("cost"):
        run(HERE/"窗口推理开销"/"measure.py")
        run(HERE/"轻量化与开销"/"profile_models.py","--jobs","2")
        run(HERE/"轻量化与开销"/"measure_extraction.py","--dataset",args.dataset)
    if active("wsl"):
        run(HERE/"WSL2良性误报"/"score.py")
    if args.stage=="wsl":
        run(HERE/"WSL2良性误报"/"verify_wsl.py")
    if active("verify"):
        run(HERE/"核对补充结果.py")


if __name__=="__main__":
    main()
