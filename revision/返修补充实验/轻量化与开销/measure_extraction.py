"""Measure the existing four-architecture Parquet-to-feature pipeline in a fresh process."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for block in iter(lambda: inp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "结果")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    prepare = ROOT / "返修实验" / "多模态" / "prepare_multimodal.py"
    original = prepare.parent / "features.parquet"
    inv = ROOT / "返修数据核查" / "逐哈希样本清单.csv"
    env = {**os.environ, "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1",
           "MKL_NUM_THREADS":"1", "ARROW_NUM_THREADS":"1", "PYTHONIOENCODING":"utf-8"}
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".extract-") as temp:
        with (Path(temp) / "pipeline.log").open("wb") as log:
            start = time.perf_counter()
            child = subprocess.Popen([sys.executable, str(prepare), "--dataset", str(args.dataset),
                                      "--samples", str(inv), "--out-dir", temp], env=env, stdout=log, stderr=subprocess.STDOUT)
            proc = psutil.Process(child.pid)
            peak, samples, max_threads = 0, 0, 0
            while child.poll() is None:
                try:
                    stats = proc.memory_info()
                    peak = max(peak, stats.rss)
                    max_threads = max(max_threads, proc.num_threads())
                    samples += 1
                except psutil.NoSuchProcess:
                    pass
                time.sleep(.02)
            elapsed = time.perf_counter() - start
        if child.returncode:
            raise RuntimeError((Path(temp)/"pipeline.log").read_text(encoding="utf-8",errors="replace")[-2500:])
        result = Path(temp)/"features.parquet"
        same_digest = file_hash(original) == file_hash(result)
        if not same_digest:
            pd.testing.assert_frame_equal(pd.read_parquet(original), pd.read_parquet(result), check_exact=True)
        manifest = json.loads((Path(temp)/"manifest.json").read_text(encoding="utf-8"))
        n = int(manifest["rows"])
        info = {"operation":"fresh Python process executing prepare_multimodal.py on all four published architectures",
                "sampling_interval_seconds":.02,"rss_samples":samples,"max_observed_process_threads":max_threads,
                "wall_seconds":elapsed,"peak_sampled_process_rss_mib":peak/(1024**2),
                "complete_case_outputs":n,"ms_per_complete_output_amortized":elapsed*1000/n,
                "output_parquet_mib":result.stat().st_size/(1024**2),"output_features":len(manifest["features"]),
                "file_bytes_identical_to_reference":same_digest,"values_identical_to_reference":True,
                "program_sha256":file_hash(prepare),"inventory_sha256":file_hash(inv),
                "reference_feature_sha256":file_hash(original),"python":platform.python_version(),
                "platform":platform.platform(),"numpy":np.__version__,"psutil":psutil.__version__,
                "scope":"includes interpreter startup, archive and processed Parquet reads, all four-architecture PCAP/STRACE/SAR aggregation, joins, checks and output compression/write. Includes excluded IDs' inputs; per-output time is wall time divided by 17023, not single-file latency. Filesystem cache state and other shared-machine workloads uncontrolled. Excludes live telemetry, malware execution, QEMU capture, raw-PCAP engineering and device energy."}
        (args.output/"extraction_profile.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(info,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
