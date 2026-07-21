#!/usr/bin/env bash
# =============================================================================
# CIC-YNU-IoTMal2026 基线与评估陷阱论文 —— 一键实验流水线
#
# 产出对应论文六张表 (映射见 make_paper_tables.py):
#   E1  行级随机切分基线 (现行协议)          -> Table 2/3/4
#   E2  按 Hash 分组切分 + 样本级评估         -> Table 4/6
#   E3  Unknown 消融 (a: 行级, b: 分组)      -> Table 4
#   E4  特征判别力与冲突分析 (全量 + 分架构)   -> Table 3
#   E5  三模态融合 5 折 CV + 留一架构泛化      -> Table 5
#   最后自动汇总: make_paper_tables.py       -> paper_tables/*.csv
#
# 用法: 修改下方路径配置后  bash run_paper_experiments.sh
# 断点续跑: 每阶段完成后写 .done 标记, 重跑会自动跳过已完成阶段
# =============================================================================
set -uo pipefail

# ---------- 路径配置(按你的服务器修改) ----------
BASE=/root/模型-依赖-说明
MERGED=$BASE/processed/YNU_2026_pcap_all_arch.parquet   # merge 脚本的产物
ARCH_ROOT=$BASE/arch_data        # 四个架构 zip 解压后的根目录
ZIP_DIR=$BASE                    # arm.zip/mips.zip/mipsel.zip/x86.zip 所在目录
OUT=$BASE/paper_out
PY=python3
EPOCHS=20
COMMON="--balance_train_only --threshold_mode val_macro_f1 --class_weight_mode balanced --epochs $EPOCHS --max_rows 0"

mkdir -p "$OUT"
cd "$(dirname "$0")"

run () {  # run <阶段名> <命令...>
  local name=$1; shift
  if [[ -f "$OUT/.${name}.done" ]]; then echo "[跳过] $name 已完成"; return 0; fi
  echo "========== [$name] 开始 $(date '+%F %T') =========="
  if "$@" 2>&1 | tee "$OUT/${name}.log"; then
    touch "$OUT/.${name}.done"
    echo "========== [$name] 完成 $(date '+%F %T') =========="
  else
    echo "!!!!!!!!!! [$name] 失败, 查看 $OUT/${name}.log !!!!!!!!!!"
    exit 1
  fi
}

# ---------- E0: 解压四个架构(已解压则跳过) ----------
e0 () {
  mkdir -p "$ARCH_ROOT"
  for a in arm mips mipsel x86; do
    if compgen -G "$ARCH_ROOT/$a/**/pcap.parquet" > /dev/null 2>&1 || \
       [[ -n "$(find "$ARCH_ROOT/$a" -name pcap.parquet 2>/dev/null | head -1)" ]]; then
      echo "[E0] $a 已就绪"
    elif [[ -f "$ZIP_DIR/$a.zip" ]]; then
      echo "[E0] 解压 $a.zip ..."
      unzip -q -o "$ZIP_DIR/$a.zip" -d "$ARCH_ROOT/$a"
    else
      echo "[E0][警告] 缺 $ZIP_DIR/$a.zip 且 $ARCH_ROOT/$a 无数据 — E5 将缺少该架构"
    fi
  done
}
run E0_unzip e0

arch_dir () { dirname "$(find "$ARCH_ROOT/$1" -name pcap.parquet 2>/dev/null | head -1)" | xargs dirname; }

# ---------- E1: 行级随机切分(现行协议, 含冲突审计/家族归因) ----------
run E1_rowsplit  $PY binary_cnn_bilstm_attention_v3.py --data_path "$MERGED" \
    --out_dir "$OUT/E1_rowsplit" $COMMON

# ---------- E2: 按 Hash 分组切分 + 样本级评估 ----------
run E2_hashsplit $PY binary_cnn_bilstm_attention_v3.py --data_path "$MERGED" \
    --out_dir "$OUT/E2_hashsplit" $COMMON --split_by_hash --no_collision_audit

# ---------- E3: Unknown 消融 ----------
run E3a_rowsplit_noUnknown  $PY binary_cnn_bilstm_attention_v3.py --data_path "$MERGED" \
    --out_dir "$OUT/E3a_rowsplit_noUnknown" $COMMON --exclude_families Unknown --no_collision_audit
run E3b_hashsplit_noUnknown $PY binary_cnn_bilstm_attention_v3.py --data_path "$MERGED" \
    --out_dir "$OUT/E3b_hashsplit_noUnknown" $COMMON --exclude_families Unknown --split_by_hash --no_collision_audit

# ---------- E4: 特征判别力与冲突(全量 + 分架构) ----------
e4 () {
  $PY feature_overlap_analysis.py --data_path "$MERGED" --max_rows 0 \
      --out_dir "$OUT/E4_overlap_all" || return 1
  for a in arm mips mipsel x86; do
    p=$(find "$ARCH_ROOT/$a" -name pcap.parquet 2>/dev/null | head -1)
    [[ -z "$p" ]] && { echo "[E4] 跳过 $a (无数据)"; continue; }
    $PY feature_overlap_analysis.py --data_path "$p" --max_rows 0 \
        --out_dir "$OUT/E4_overlap_$a" || return 1
  done
}
run E4_overlap e4

# ---------- E5: 三模态融合 + 留一架构泛化 ----------
e5 () {
  local args=()
  for a in arm mips mipsel x86; do
    d=$(arch_dir "$a")
    [[ -n "$d" && "$d" != "." ]] && args+=(--arch_dir "$a:$d")
  done
  [[ ${#args[@]} -eq 0 ]] && { echo "[E5] 无可用架构目录"; return 1; }
  $PY multimodal_sample_level.py "${args[@]}" \
      --out_dir "$OUT/E5_multimodal" --cv_folds 5 --leave_one_arch_out
}
run E5_multimodal e5

# ---------- 汇总论文表格 ----------
run T_tables $PY make_paper_tables.py --out_dir "$OUT" --data_path "$MERGED"

echo ""
echo "全部完成。论文表格在: $OUT/paper_tables/"
echo "关键产出: E1/E2 的 results.json、per_family_recall.csv、feature_collision_report.csv、"
echo "          E2 的 sample_predictions.csv、E5 的 cv_results.csv 与 loao_results.csv"
