#!/usr/bin/env python3
"""Assemble the six paper tables from run_paper_experiments.sh outputs.

Tables (written to <out_dir>/paper_tables/):
  table1_dataset_anatomy.csv    arch x family: samples, rows, rows/sample
  table2_leakage.csv            row-random split leakage quantification
  table3_collision.csv          feature-collision audit, overall + per arch
  table4_protocol_matrix.csv    {split} x {unknown policy} x {eval level}
  table5_modality_loao.csv      modality ablation CV + leave-one-arch-out
  table6_per_family.csv         per-family detection, window & sample level

Every table tolerates missing stage outputs (prints a warning and skips),
so it can be run at any point during the pipeline.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def label_to_binary(value):
    text = str(value).strip().lower()
    if "benign" in text or text in {"normal", "0", "false"}:
        return 0
    return 1


def load_json(path):
    if not os.path.exists(path):
        print(f"[skip] missing {path}")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(df, out_dir, name):
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    print(f"\n===== {name} =====")
    print(df.to_string(index=False))
    return path


# ---------------------------------------------------------------- Table 1 & 2
def table1_and_2(data_path, tab_dir, seed=42, test_size=0.2):
    if not data_path or not os.path.exists(data_path):
        print("[skip] --data_path not provided/found; Tables 1-2 skipped")
        return
    cols = ["Hash", "MalwareFamily", "Arch"]
    df = pd.read_parquet(data_path, columns=None)
    df.columns = [str(c).strip() for c in df.columns]
    have = [c for c in cols if c in df.columns]
    meta = df[have].copy()

    # Table 1
    if {"Hash", "MalwareFamily"}.issubset(meta.columns):
        g = meta.groupby([c for c in ["Arch", "MalwareFamily"] if c in meta.columns])
        t1 = g.agg(rows=("Hash", "size"), samples=("Hash", "nunique")).reset_index()
        t1["rows_per_sample"] = (t1["rows"] / t1["samples"]).round(1)
        save(t1, tab_dir, "table1_dataset_anatomy.csv")

    # Table 2: reproduce the E1 row-random split deterministically
    from sklearn.model_selection import train_test_split

    y = meta["MalwareFamily"].map(label_to_binary).values
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    rows = [{"metric": "test rows total", "value": len(te)}]
    if "Hash" in meta.columns:
        hshare = np.isin(meta["Hash"].values[te], pd.unique(meta["Hash"].values[tr])).mean()
        rows.append({"metric": "test rows whose Hash also appears in train (%)",
                     "value": round(100 * hshare, 2)})
    # exact duplicate feature vectors crossing the split
    feat = df.drop(columns=[c for c in ["Hash", "MalwareFamily", "Arch"] if c in df.columns])
    feat = feat.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    feat = feat.loc[:, feat.nunique() > 1].astype(np.float32)
    X = np.ascontiguousarray(feat.values)
    keys = X.view([("", X.dtype)] * X.shape[1]).reshape(-1)
    dup = np.isin(keys[te], keys[tr]).mean()
    rows.append({"metric": "test rows with EXACT duplicate feature vector in train (%)",
                 "value": round(100 * dup, 2)})
    rows.append({"metric": "group split by Hash: cross-split Hash overlap (%)", "value": 0.0})
    save(pd.DataFrame(rows), tab_dir, "table2_leakage.csv")


# -------------------------------------------------------------------- Table 3
def table3(out_dir, tab_dir):
    rows = []
    r = load_json(os.path.join(out_dir, "E1_rowsplit", "results.json"))
    if r and r.get("collision_audit"):
        c = r["collision_audit"]
        c2 = {"scope": "all-arch merged", **c}
        rows.append(c2)
    for a in ["arm", "mips", "mipsel", "x86"]:
        p = os.path.join(out_dir, f"E4_overlap_{a}", "collision_vs_feature_subset.csv")
        if os.path.exists(p):
            d = pd.read_csv(p).iloc[0]
            rows.append({
                "scope": a,
                "n_rows": None,
                "n_unique_feature_vectors": int(d["n_unique_vectors"]),
                "n_conflicting_vectors": int(d["n_conflicting_vectors"]),
                "n_rows_on_conflicting_vectors": int(d["rows_on_conflicting_vectors"]),
                "irreducible_error_lower_bound_rows": int(d["bayes_error_lower_bound_rows"]),
                "irreducible_error_lower_bound_rate": None,
            })
    if rows:
        save(pd.DataFrame(rows), tab_dir, "table3_collision.csv")
    else:
        print("[skip] Table 3: no collision outputs found")


# -------------------------------------------------------------------- Table 4
def extract_run(out_dir, stage, split, unknown_policy):
    r = load_json(os.path.join(out_dir, stage, "results.json"))
    if r is None:
        return []
    cm = r.get("confusion_matrix")
    fpr = None
    if cm:
        tn, fp = cm[0]
        fpr = fp / max(tn + fp, 1)
    f1k = (r.get("fixed_fpr_attack_recall") or {}).get("fpr_0.001", {})
    base = {
        "stage": stage, "split": split, "unknown": unknown_policy,
        "n_test": r.get("n_test_samples"),
    }
    rows = [{
        **base, "eval_level": "window",
        "accuracy": r.get("accuracy"), "macro_f1": r.get("macro_f1"),
        "mcc": r.get("mcc"),
        "attack_recall": r.get("recall_attack"),
        "benign_fpr": fpr,
        "recall_at_fpr_0.001": f1k.get("attack_recall"),
    }]
    for rule, m in (r.get("sample_level_metrics") or {}).items():
        rows.append({
            **base, "eval_level": f"sample[{rule}]",
            "accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"),
            "mcc": None, "attack_recall": m.get("attack_recall"),
            "benign_fpr": (1 - m["benign_recall"]) if m.get("benign_recall") is not None else None,
            "recall_at_fpr_0.001": None, "n_test": m.get("n_samples"),
        })
    return rows


def table4(out_dir, tab_dir):
    rows = []
    rows += extract_run(out_dir, "E1_rowsplit", "row-random", "as attack")
    rows += extract_run(out_dir, "E2_hashsplit", "group-by-hash", "as attack")
    rows += extract_run(out_dir, "E3a_rowsplit_noUnknown", "row-random", "excluded")
    rows += extract_run(out_dir, "E3b_hashsplit_noUnknown", "group-by-hash", "excluded")
    if rows:
        save(pd.DataFrame(rows).round(4), tab_dir, "table4_protocol_matrix.csv")
    else:
        print("[skip] Table 4: no stage results found")


# -------------------------------------------------------------------- Table 5
def table5(out_dir, tab_dir):
    parts = []
    p = os.path.join(out_dir, "E5_multimodal", "cv_results.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        d.insert(0, "experiment", "5-fold CV")
        parts.append(d)
    p = os.path.join(out_dir, "E5_multimodal", "loao_results.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        d.insert(0, "experiment", "leave-one-arch-out (fusion)")
        parts.append(d)
    if parts:
        save(pd.concat(parts, ignore_index=True).round(4), tab_dir, "table5_modality_loao.csv")
    else:
        print("[skip] Table 5: E5 outputs not found")


# -------------------------------------------------------------------- Table 6
def table6(out_dir, tab_dir):
    stage = "E2_hashsplit"
    parts = []
    p = os.path.join(out_dir, stage, "per_family_recall.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        d.insert(0, "eval_level", "window")
        parts.append(d)
    p = os.path.join(out_dir, stage, "sample_predictions.csv")
    if os.path.exists(p):
        sp = pd.read_csv(p)
        g = sp.groupby("family").agg(
            n_test=("hash", "size"),
            label_attack_share=("y", "mean"),
            pred_attack_share=("pred_frac_030", "mean"),
        ).reset_index()
        g["correct_rate"] = np.where(
            g["label_attack_share"] >= 0.5,
            g["pred_attack_share"], 1 - g["pred_attack_share"],
        )
        g.insert(0, "eval_level", "sample[frac_0.3]")
        parts.append(g)
    if parts:
        save(pd.concat(parts, ignore_index=True).round(4), tab_dir, "table6_per_family.csv")
    else:
        print(f"[skip] Table 6: {stage} outputs not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True, help="paper_out directory")
    ap.add_argument("--data_path", default="", help="merged parquet (Tables 1-2)")
    args = ap.parse_args()
    tab_dir = os.path.join(args.out_dir, "paper_tables")
    os.makedirs(tab_dir, exist_ok=True)

    table1_and_2(args.data_path, tab_dir)
    table3(args.out_dir, tab_dir)
    table4(args.out_dir, tab_dir)
    table5(args.out_dir, tab_dir)
    table6(args.out_dir, tab_dir)
    print(f"\n[DONE] tables in {tab_dir}")


if __name__ == "__main__":
    main()
