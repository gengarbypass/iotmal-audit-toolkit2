"""Reconstruct the original STRACE-only RF from historical inputs and seal it before WSL scoring.

This script uses only release-side data and stored internal predictions. It never loads WSL traces.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / "返修实验"
PAIR = PREVIOUS / "短足迹配对"
sys.path.insert(0, str(PAIR))
from paired_footprints import digest, read_ids
from extend_strace_coverage import raw_test_trace


def check_probabilities(model, test, original):
    if not test.index.is_unique or not test.index.equals(original.index):
        raise ValueError("History and rebuilt samples differ")
    scores = model.predict_proba(test.to_numpy(np.float32))[:, 1]
    predictions = (scores > 0.5).astype("int8")
    np.testing.assert_array_equal(scores, original["strace_score"].to_numpy(dtype=float))
    np.testing.assert_array_equal(predictions, original["strace_pred"].to_numpy(dtype=int))
    return scores, predictions


def freeze(dataset, out):
    src = PREVIOUS / "多模态"
    audit = ROOT / "返修数据核查"
    files = {"features": src / "features.parquet", "manifest": src / "manifest.json",
             "splits": audit / "返修版哈希划分.csv", "inventory": audit / "逐哈希样本清单.csv",
             "history": PAIR / "results" / "protocol.json",
             "complete_test": PAIR / "results" / "paired_test_predictions.parquet",
             "expanded_test": PAIR / "strace_extension" / "strace_coverage_predictions.parquet",
             "original_fitting_code": PAIR / "paired_footprints.py"}
    old = json.loads(files["history"].read_text(encoding="utf8"))
    digests = {name: digest(path) for name, path in files.items()}
    for key in ["features", "splits", "inventory"]:
        if digests[key] != old["input_sha256"][files[key].name]:
            raise ValueError(f"Frozen release-side input changed: {key}")
    full = read_ids(files["features"], "Hash")
    split = read_ids(files["splits"], "Hash")
    inventory = read_ids(files["inventory"], "原始Hash标识")
    cols = [c for c in full if c.startswith("st_")]
    assert cols == old["strace_columns"] and len(cols) == 181
    assert old["seed"] == 42 and old["trees"] == 200 and old["class_weight"] == "balanced"
    assert old["sklearn"] == sklearn.__version__
    stage = split.loc[full.index, "返修版组别"]
    train = full.loc[stage.eq("train")]
    label = train.MalwareFamily.str.casefold().ne("benign").astype(int)
    assert len(train) == old["n_train"] == 11895 and label.sum() == old["train_attack"] == 5393
    assert train.index.is_monotonic_increasing
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=2)
    model.fit(train[cols].to_numpy(np.float32), label)
    assert tuple(model.classes_) == (0, 1)

    paired = read_ids(files["complete_test"], "Hash")
    complete = paired.loc[paired["has_host_prediction"]].copy()
    assert list(full.index[stage.eq("test")]) == list(complete.index) and len(complete) == 3428
    check_probabilities(model, full.loc[complete.index, cols], complete)
    expanded = read_ids(files["expanded_test"], "Hash")
    expanded = expanded.loc[expanded["has_host_prediction"]].copy()
    assert len(expanded) == 3536 and expanded.index.intersection(train.index).empty
    test_features = raw_test_trace(dataset, json.loads(files["manifest"].read_text(encoding="utf8")),
                                   inventory, expanded.index, cols)
    np.testing.assert_array_equal(full.loc[complete.index, cols], test_features.loc[complete.index, cols])
    scores, preds = check_probabilities(model, test_features, expanded)
    test_result = expanded[["Arch", "MalwareFamily", "y_true", "previously_evaluable"]].copy()
    test_result["historical_score"] = expanded["strace_score"]
    test_result["frozen_score"] = scores
    test_result["frozen_pred"] = preds
    rates = []
    for scope, part in [("all", test_result), *list(test_result.groupby("Arch"))]:
        benign = part.loc[part.y_true.eq(0)]
        rates.append(dict(scope=scope, files=len(part), benign_files=len(benign),
                          false_positives=int(benign.frozen_pred.sum())))
    baseline = pd.DataFrame(rates)
    assert baseline.iloc[0].benign_files == 1968 and baseline.iloc[0].false_positives == 0
    out.mkdir(parents=True, exist_ok=True)
    frozen_names = ["frozen_model.joblib", "frozen_training_ids.csv", "internal_reference_predictions.parquet",
                    "internal_reference_fpr.csv", "frozen_model.json"]
    with TemporaryDirectory(dir=out, prefix=".freeze-") as temp:
        work = Path(temp)
        model_path = work / frozen_names[0]
        joblib.dump(model, model_path, compress=3, protocol=5)
        loaded = joblib.load(model_path)
        check_probabilities(loaded, test_features, expanded)
        train[["Arch", "MalwareFamily"]].assign(y_true=label).to_csv(work / frozen_names[1], encoding="utf-8-sig")
        test_result.reset_index().to_parquet(work / frozen_names[2], index=False)
        baseline.to_csv(work / frozen_names[3], index=False, encoding="utf-8-sig")
        receipt = {
            "provenance": "Previous Hash-split complete-case STRACE-only paired experiment. The original run retained predictions, not a serialized forest. This model uses its recorded training input, IDs, order and RF configuration; predictions and decisions match exactly for all saved test examples, including the coverage extension.",
            "model_file": frozen_names[0], "model_sha256": digest(model_path), "threshold": 0.5,
            "decision": "attack iff predict_proba[:, 1] > 0.5; equality assigned benign",
            "model_class": "RandomForestClassifier", "model_params": model.get_params(),
            "feature_columns": cols, "dtype": "float32",
            "feature_definition": "log1p(float32(per-file sum of the released rolling-20 Call_* rows)); model column order preserved, absent schema columns set to zero as in original matrix",
            "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                         "sklearn": sklearn.__version__, "joblib": joblib.__version__},
            "training": {"ids": len(train), "benign": int((label == 0).sum()), "attack": int(label.sum()),
                         "id_order": "ascending release Hash", "sha256_training_ids_file": digest(work / frozen_names[1])},
            "original_run_inputs": {name: {"relative_path": path.relative_to(ROOT).as_posix(),
                                           "sha256": digests[name]} for name, path in files.items()},
            "checked": {"original_complete_case_predictions": len(complete), "original_expanded_predictions": len(expanded),
                        "max_abs_score_difference": 0.0, "prediction_disagreements": 0,
                        "reloaded_model_probabilities_equal_on_all_3536": True,
                        "overlap_between_original_training_and_internal_test": 0,
                        "baseline": rates},
            "output_sha256": {name: digest(work / name) for name in frozen_names[:-1]}}
        dest = out / frozen_names[-1]
        if dest.exists():
            previous = json.loads(dest.read_text(encoding="utf8"))
            frozen_at = previous.pop("frozen_at_utc")
            if previous != receipt or any(digest(out / name) != receipt["output_sha256"][name]
                                          for name in frozen_names[:-1]):
                raise RuntimeError("An existing model freeze differs. Use a new --out directory for validation.")
            print("Existing freeze reproduced, first timestamp:", frozen_at)
            return
        receipt["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
        (work / frozen_names[-1]).write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf8")
        for name in frozen_names:
            (work / name).replace(out / name)
    print("Frozen", receipt["frozen_at_utc"], receipt["model_sha256"], flush=True)
    print(baseline.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        freeze(args.dataset, args.out)
