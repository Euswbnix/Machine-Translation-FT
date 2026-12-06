#!/bin/bash
# E0.6-LR: the UN triple (ft_un_div, ft_un_rep, ft_un_random) at lr_scale 0.15 and 0.4,
# 5 seeds each (30 runs total, ~12 GPU-hours), reusing the verified E0.6 data directory
# read-only. Separate section and tag (decisions_brief.md, OD 17); does not change any E0.6
# reading.
#
#   GPUS=4 bash phase0/e06_lr_run.sh
#
# Environment variables:
#   DATA              verified E0.6 data directory, read-only (default: $SFT/data/phase0_e06)
#   FLORES_SRC / FLORES_REF (or FLORES_DIR)   optional local FLORES+ devtest files
#   E06_LR1_RESULTS   optional E0.6 lr_scale=1.0 probe TSV for the descriptive three-point table
#                     (default: $SFT/results/e06_probe.tsv if present)
#   GPUS / EVAL_JOBS / MT / SFT / PY / CKPT   paths and parallelism
#
# Reuses DATA strictly read-only: stops immediately if "e06_build.py --verify --dir $DATA"
# fails, and never builds or modifies the sets. (Note: if warm_cache.py has not yet built
# trainer *.cached_256.npz files in DATA, it creates them on first run; if E0.6 already ran on
# this box, those caches already exist and DATA is untouched.)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SFT="${SFT:-$(cd "$HERE/.." && pwd)}"
export PY="${PY:-$(command -v python || command -v python3 || echo python)}"
export CONDITIONS=ft_un_div,ft_un_rep,ft_un_random
export SEEDS=42,1,2,3,4
export DATA="${DATA:-$SFT/data/phase0_e06}"
WORK="$(dirname "$SFT")"
mkdir -p "$SFT/logs" "$SFT/results"
CONSOLE="$SFT/logs/e06_lr_console.log"
say() { printf '\n>>> %s %s\n' "$(date -Is)" "$*"; }

resolve_flores() {
  FLORES_ARGS=()
  local fsrc="${FLORES_SRC:-}" fref="${FLORES_REF:-}"
  if [ -n "$fsrc" ] || [ -n "$fref" ]; then
    if [ -z "$fsrc" ] || [ -z "$fref" ]; then
      echo "REFUSED: set BOTH FLORES_SRC and FLORES_REF (only one was set)"
      return 1
    fi
    if [ ! -s "$fsrc" ] || [ ! -s "$fref" ]; then
      echo "REFUSED: FLORES_SRC ($fsrc) or FLORES_REF ($fref) is missing or empty"
      return 1
    fi
    FLORES_ARGS=(--flores-src "$fsrc" --flores-ref "$fref")
    return 0
  fi
  if [ -n "${FLORES_DIR:-}" ]; then
    if [ -s "$FLORES_DIR/devtest.en" ] && [ -s "$FLORES_DIR/devtest.fr" ]; then
      FLORES_ARGS=(--flores-src "$FLORES_DIR/devtest.en" --flores-ref "$FLORES_DIR/devtest.fr")
      return 0
    elif [ -s "$FLORES_DIR/flores_devtest.en" ] && [ -s "$FLORES_DIR/flores_devtest.fr" ]; then
      FLORES_ARGS=(--flores-src "$FLORES_DIR/flores_devtest.en" --flores-ref "$FLORES_DIR/flores_devtest.fr")
      return 0
    else
      echo "REFUSED: FLORES_DIR=$FLORES_DIR does not contain devtest.{en,fr} or flores_devtest.{en,fr}; set FLORES_SRC and FLORES_REF"
      return 1
    fi
  fi
  if [ -s "$DATA/flores_devtest.en" ] && [ -s "$DATA/flores_devtest.fr" ]; then
    FLORES_ARGS=(--flores-src "$DATA/flores_devtest.en" --flores-ref "$DATA/flores_devtest.fr")
  fi
  return 0
}

run_one_rate() {
  local probe="$1" lr="$2" mt="$3" ckpt="$4" eval_jobs="$5"
  say "E0.6-LR pass: PROBE=$probe LR=$lr (15 runs: UN triple x 5 seeds)"
  PROBE="$probe" LR="$lr" MT="$mt" bash "$HERE/probe_run.sh"
  local rc=$?
  say "decode and keep outputs for $probe (LR=$lr)"
  local drc=1
  if [ -s "$SFT/configs/phase0_${probe}/run_stage2.sh" ]; then
    local dec_args=(
      "$HERE/e06_decode.py"
      --mt-root "$mt"
      --runner "$SFT/configs/phase0_${probe}/run_stage2.sh"
      --lr-scale "$lr"
      --baseline-ckpt "$ckpt"
      --baseline-config "$SFT/configs/sft_base_enfr.yaml"
      --controls-dir "$DATA"
      --out "$SFT/results/${probe}_outputs"
      --probe-tsv "$SFT/results/${probe}_probe.tsv"
      --probe-name "$probe"
      --max-src-tokens 254
      --jobs "$eval_jobs"
    )
    if [ "${#FLORES_ARGS[@]}" -gt 0 ]; then
      dec_args+=("${FLORES_ARGS[@]}")
    fi
    PYTHONPATH="$mt" "$PY" "${dec_args[@]}"
    drc=$?
  else
    echo "  skipping decode: $SFT/configs/phase0_${probe}/run_stage2.sh does not exist"
  fi
  echo "E0.6-LR $probe (LR=$lr): probe_run rc=$rc  decode rc=$drc"
  [ "$rc" -eq 0 ] && [ "$drc" -eq 0 ]
}

main() {
  local mt="${MT:-$WORK/Machine_translation}" free
  local ckpt="${CKPT:-ckpt_hf/enfr_base_v1.1_averaged.pt}"
  local eval_jobs="${EVAL_JOBS:-${GPUS:-1}}"

  if ! "$PY" "$HERE/e06_build.py" --verify --dir "$DATA"; then
    echo "REFUSED: $DATA is not a verified E0.6 build. Build E0.6 first (phase0/e06_run.sh); e06_lr_run.sh reuses DATA read-only."
    return 1
  fi
  resolve_flores || return 1

  # Upfront disk check for remaining E0.6-LR runs across both rates (up to 30 runs = 100 GB).
  local done_lr=0 root=""
  for mjson in "$SFT/configs/phase0_e06lr015/matrix.json" "$SFT/configs/phase0_e06lr04/matrix.json" "$SFT/configs/phase0_e06/matrix.json"; do
    if [ -s "$mjson" ]; then
      root=$("$PY" -c 'import json, sys; print((json.load(open(sys.argv[1])).get("controls_sha") or "")[:12])' "$mjson" 2>/dev/null)
      [ -n "$root" ] && break
    fi
  done
  if [ -n "$root" ] && [ -d "$mt/checkpoints/phase0/$root" ]; then
    local d015 d04
    d015=$(find "$mt/checkpoints/phase0/$root" -path "*_lr0.15_s*/final.pt" 2>/dev/null | wc -l | tr -d ' ')
    d04=$(find "$mt/checkpoints/phase0/$root" -path "*_lr0.4_s*/final.pt" 2>/dev/null | wc -l | tr -d ' ')
    done_lr=$(( d015 + d04 ))
  fi
  local rem=$(( 30 > done_lr ? 30 - done_lr : 0 ))
  local need_gb=$(( rem * 3 + 10 ))
  free=$(df -Pk "$mt" 2>/dev/null | awk 'NR==2 {print int($4 / 1048576)}')
  if [ -n "$free" ] && [ "$free" -lt "$need_gb" ]; then
    echo "NOT ENOUGH DISK: $free GB free under $mt; E0.6-LR needs about $need_gb GB ($rem runs remaining x 3 GB + 10)"
    return 1
  fi

  {
    echo "===== $(date -Is) on $(hostname) ====="
    echo "SFT  $(git -C "$SFT" rev-parse HEAD 2>&1)  tracked diff sha256: $(git -C "$SFT" diff HEAD 2>/dev/null | sha256sum 2>/dev/null | cut -c1-64)  status: $(git -C "$SFT" status --porcelain 2>/dev/null | tr '\n' ';')"
    echo "MT   $(git -C "$mt" rev-parse HEAD 2>&1)  diff sha256: $(git -C "$mt" diff 2>/dev/null | sha256sum 2>/dev/null | cut -c1-64)"
    echo "DATA $DATA (reused read-only)"
    "$PY" -c 'import sys, torch; print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)' 2>&1
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>&1
    echo "--- pip freeze"
    "$PY" -m pip freeze 2>&1
  } >> "$SFT/results/e06_lr_box.txt"

  run_one_rate e06lr015 0.15 "$mt" "$ckpt" "$eval_jobs"
  local rc015=$?
  run_one_rate e06lr04 0.4 "$mt" "$ckpt" "$eval_jobs"
  local rc04=$?

  say "apply the pre-stated E0.6-LR outcomes"
  local lr1="${E06_LR1_RESULTS:-$SFT/results/e06_probe.tsv}"
  local rep_args=(
    "$HERE/e06_report.py" --lr
    --lr015 "$SFT/results/e06lr015_probe.tsv"
    --lr04 "$SFT/results/e06lr04_probe.tsv"
    --logdir015 "$SFT/logs/phase0_e06lr015"
    --logdir04 "$SFT/logs/phase0_e06lr04"
    --expect-seeds 5
  )
  [ -s "$lr1" ] && rep_args+=(--lr1 "$lr1")
  "$PY" "${rep_args[@]}" | tee "$SFT/results/e06_lr_report.txt"
  local rrc=${PIPESTATUS[0]}
  echo "E0.6-LR e06lr015 rc=$rc015  e06lr04 rc=$rc04  report rc=$rrc"
  [ "$rc015" -eq 0 ] && [ "$rc04" -eq 0 ] && [ "$rrc" -eq 0 ]
}

main 2>&1 | tee -a "$CONSOLE"
status=${PIPESTATUS[0]}

cd "$SFT" || exit 1
items=()
for p in data/phase0_e06/manifest.json \
         logs/phase0_e06lr015 logs/phase0_e06lr04 logs/e06_lr_console.log \
         configs/phase0_e06lr015 configs/phase0_e06lr04 \
         results/e06lr015_probe.tsv results/e06lr015_probe.meta.json \
         results/e06lr015_probe.partial.tsv results/e06lr015_probe.partial.meta.json \
         results/e06lr015_outputs \
         results/e06lr04_probe.tsv results/e06lr04_probe.meta.json \
         results/e06lr04_probe.partial.tsv results/e06lr04_probe.partial.meta.json \
         results/e06lr04_outputs \
         results/e06_lr_report.txt results/e06_lr_box.txt \
         results/.e03_collect_cache.json results/filtered_tests; do
  [ -e "$p" ] && items+=("$p")
done
extra=()
for f in sft_rev.txt mt_rev.txt pip_freeze_env.txt accept_base.log accept_valid_bleu.txt; do
  [ -e "$WORK/$f" ] && extra+=("$f")
done
ART="$SFT/results/e06_lr_artifacts.tar.gz"
packed=1
if [ "${#items[@]}" -gt 0 ]; then
  tar_args=(--exclude='*.npz' --exclude='*.tmp' "${items[@]}")
  if [ "${#extra[@]}" -gt 0 ]; then
    tar_args+=(-C "$WORK" "${extra[@]}")
  fi
  tar -czf "$ART" "${tar_args[@]}" && packed=0
fi
if [ "$packed" -eq 0 ]; then
  sum=$(sha256sum "$ART" 2>/dev/null || shasum -a 256 "$ART")
  printf '\n>>> %s artifacts: %s\n    sha256 %s\n    copy it off this box and check the hash BEFORE the box is destroyed\n' \
    "$(date -Is)" "$ART" "${sum%% *}"
else
  echo "PACKING FAILED: copy logs/, configs/phase0_e06lr*, and results/ by hand"
  [ "$status" -eq 0 ] && status=1
fi
exit "$status"
