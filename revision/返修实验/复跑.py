"""从发布版数据和返修划分重跑实验。默认仅运行本轮窗口主实验。
python 复跑.py --dataset "D:/CIC-YNU-IoTMal Dataset 2026"
python 复跑.py --dataset "/data/CIC-YNU-IoTMal Dataset 2026" --stage all --device cuda
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--stage", choices=("window", "multimodal", "all"), default="window")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", type=Path, default=HERE/"复跑输出")
    p.add_argument("--split", type=Path, default=HERE.parent/"返修数据核查"/"返修版哈希划分.csv")
    p.add_argument("--inventory", type=Path, default=HERE.parent/"返修数据核查"/"逐哈希样本清单.csv")
    args = p.parse_args()
    if args.threads < 1 or args.jobs < 1:
        p.error("threads and jobs must be positive")
    root, dest = args.dataset.resolve(), args.out.resolve()
    if not root.is_dir() or dest == root or root in dest.parents:
        p.error("Supply an existing dataset directory and an output path outside it")
    dest.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "PYTHONUTF8":"1"}
    def run(script, *options):
        command = [sys.executable, "-u", str(HERE / script), *map(str, options)]
        print(subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, env=env, check=True)
    cache=dest/"cache"; win=dest/"window_seed42"; multi=dest/"multimodal"
    if args.stage in ("window","all"):
        run("窗口模型/prepare_window.py", "--dataset", root, "--split", args.split, "--out", cache)
        resume = ["--resume"] if (win/"training_config.json").is_file() else []
        run("窗口模型/train_window.py", "--cache",cache, "--out",win, "--seed",42,
            "--device",args.device, "--threads",args.threads, *resume)
        run("窗口模型/evaluate_window.py","--pred-dir",win,"--split-file",args.split)
    if args.stage in ("multimodal","all"):
        run("活动量对照/activity_control.py","--inventory",args.inventory,"--output",dest/"activity","--jobs",args.jobs)
        run("多模态/prepare_multimodal.py","--dataset",root,"--samples",args.inventory,"--out-dir",multi)
        run("多模态/run_multimodal.py","cv","--features",multi/"features.parquet","--output",multi/"cv","--jobs",args.jobs)
        run("多模态/run_arm_curve.py","arm","--features",multi/"features.parquet","--output",multi/"arm","--jobs",args.jobs)
        run("多模态/plot_arm.py",multi/"arm"/"逐种子逐抽样结果.csv",multi/"arm"/"ARM标签预算曲线.pdf")
    if args.stage == "all":
        run("短足迹配对/paired_footprints.py","--features",multi/"features.parquet","--inventory",args.inventory,
            "--split",args.split,"--pcap-pred",win/"evaluation"/"test_per_id_predictions.csv",
            "--out",dest/"paired_footprints","--jobs",args.jobs)
        run("短足迹配对/extend_strace_coverage.py","--dataset",root,"--features",multi/"features.parquet",
            "--inventory",args.inventory,"--split",args.split,"--paired",dest/"paired_footprints"/"paired_test_predictions.parquet",
            "--out",dest/"strace_extension","--jobs",args.jobs)


if __name__ == "__main__":
    main()
