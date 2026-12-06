#!/bin/bash
# E0.6: nine UN sets, 5 seeds each (45 runs), all on ONE machine in one session at lr_scale 1.0.
# Pre-registered in phase0/prereg_e06_draft.md + phase0/e06_decisions.json.
#
# Draft set names -> on-disk set names written by e06_build.py (SET_FILE, spec 2.4, required by
# e03_collect.py's ft_[a-z0-9_]+ condition regex):
#   ft_un_div     -> ft_un_div            ft_un_rep      -> ft_un_rep
#   ft_un_random  -> ft_un_random         R0             -> ft_un_r0
#   A_narrow      -> ft_un_a_narrow       div_narrow     -> ft_un_div_narrow
#   rep_dedup     -> ft_un_rep_dedup      div_dd         -> ft_un_div_dd
#   div_narrow_dd -> ft_un_div_narrow_dd
#
# Required environment variables when DATA is not yet built (verified by e06_build.py --verify):
#   SRC               dir with ft_topk.{en,fr,source}, ft_random.{en,fr,source}, heldout_un.{en,fr}
#   E05_DIR           E0.5 finished data directory (read-only: manifest.json + three UN anchors)
#   PRETRAIN_EN       path to v1.1 train.clean.en
#   PRETRAIN_FR       path to v1.1 train.clean.fr (required by od2_rule=c2)
#   DRY_RUN_MANIFEST  path to the registered dry-run dry_run_manifest.json (--expect-sha256-from)
#
# Optional environment variables:
#   DECISIONS         decisions JSON (default: phase0/e06_decisions.json)
#   QE_TSV / NEWS_EN / REF_LEX   optional descriptive inputs passed to e06_build.py if set
#   FLORES_SRC / FLORES_REF      local FLORES+ devtest .en/.fr files (author handles access;
#                                no script handles credentials); or FLORES_DIR holding devtest.{en,fr}
#   GPUS / EVAL_JOBS / MT / SFT / PY / DATA / CKPT   paths and parallelism
#
#   SRC=... E05_DIR=... PRETRAIN_EN=... PRETRAIN_FR=... DRY_RUN_MANIFEST=... \
#     GPUS=4 bash phase0/e06_run.sh
#
# 45 runs (9 sets x 5 seeds) at ~0.39 GPU-hours each (~18 GPU-hours; 12 waves on 4 cards).
# Rerun the same command after a crash: finished runs and already-decoded outputs are skipped.
# A set directory counts as built ONLY when "e06_build.py --verify --dir $DATA" passes.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SFT="${SFT:-$(cd "$HERE/.." && pwd)}"
export PY="${PY:-$(command -v python || command -v python3 || echo python)}"
export PROBE=e06
export CONDITIONS=ft_un_div,ft_un_rep,ft_un_random,ft_un_r0,ft_un_a_narrow,ft_un_div_narrow,ft_un_rep_dedup,ft_un_div_dd,ft_un_div_narrow_dd
export SEEDS=42,1,2,3,4          # registered five seeds
export LR=1                      # lr_scale 1.0
export DATA="${DATA:-$SFT/data/phase0_e06}"
WORK="$(dirname "$SFT")"
mkdir -p "$SFT/logs" "$SFT/results"
CONSOLE="$SFT/logs/e06_console.log"
say() { printf '\n>>> %s %s\n' "$(date -Is)" "$*"; }

resolve_flores() {
  # Sets global FLORES_ARGS=(--flores-src ... --flores-ref ...) if FLORES+ devtest is present.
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

main() {
  local mt="${MT:-$WORK/Machine_translation}" free
  local ckpt="${CKPT:-ckpt_hf/enfr_base_v1.1_averaged.pt}"
  local eval_jobs="${EVAL_JOBS:-${GPUS:-1}}"
  local decisions="${DECISIONS:-$HERE/e06_decisions.json}"
  local dec_sha="" drm_sha=""

  if ! "$PY" "$HERE/e06_build.py" --verify --dir "$DATA"; then
    : "${SRC:?SRC=<dir with ft_topk.*, ft_random.* (.en .fr .source) and heldout_un.*> is needed to build the E0.6 sets}"
    : "${E05_DIR:?E05_DIR=<E0.5 finished data directory (read-only)> is needed to build the E0.6 sets}"
    : "${PRETRAIN_EN:?PRETRAIN_EN=<path to v1.1 train.clean.en> is needed to build the E0.6 sets}"
    : "${PRETRAIN_FR:?PRETRAIN_FR=<path to v1.1 train.clean.fr (required by od2_rule=c2)> is needed to build the E0.6 sets}"
    : "${DRY_RUN_MANIFEST:?DRY_RUN_MANIFEST=<path to registered dry_run_manifest.json> is needed to build the E0.6 sets}"
    [ -s "$decisions" ] || { echo "MISSING DECISIONS file: $decisions"; return 1; }
    [ -s "$DRY_RUN_MANIFEST" ] || { echo "MISSING DRY_RUN_MANIFEST file: $DRY_RUN_MANIFEST"; return 1; }
    # Nothing is built, so all 45 runs are ahead: 45 x 3 GB + 10 = 145 GB of checkpoints.
    # Find out now rather than after the build and the cache warm-up.
    free=$(df -Pk "$mt" 2>/dev/null | awk 'NR==2 {print int($4 / 1048576)}')
    if [ -n "$free" ] && [ "$free" -lt 145 ]; then
      echo "NOT ENOUGH DISK: $free GB free under $mt; E0.6 needs about 145 GB (45 runs x 3 GB + 10)"
      return 1
    fi
    say "build the nine E0.6 sets (production build verified against dry-run sha256)"
    local build_args=(
      "$HERE/e06_build.py"
      --dir "$DATA"
      --src-dir "$SRC"
      --e05-dir "$E05_DIR"
      --pretrain-en "$PRETRAIN_EN"
      --pretrain-fr "$PRETRAIN_FR"
      --decisions "$decisions"
      --expect-sha256-from "$DRY_RUN_MANIFEST"
    )
    [ -n "${QE_TSV:-}" ] && build_args+=(--qe-tsv "$QE_TSV")
    [ -n "${NEWS_EN:-}" ] && build_args+=(--news-en "$NEWS_EN")
    [ -n "${REF_LEX:-}" ] && build_args+=(--ref-lex "$REF_LEX")
    "$PY" "${build_args[@]}" || { echo "e06_build FAILED"; return 1; }
    "$PY" "$HERE/e06_build.py" --verify --dir "$DATA" || { echo "the build did not verify"; return 1; }
  fi

  resolve_flores || return 1

  # Which code, on which machine, produced the runs: appended on every invocation, so a
  # resumed session shows up as a second entry instead of overwriting the first.
  {
    echo "===== $(date -Is) on $(hostname) ====="
    echo "SFT  $(git -C "$SFT" rev-parse HEAD 2>&1)  tracked diff sha256: $(git -C "$SFT" diff HEAD 2>/dev/null | sha256sum 2>/dev/null | cut -c1-64)  status: $(git -C "$SFT" status --porcelain 2>/dev/null | tr '\n' ';')"
    echo "MT   $(git -C "$mt" rev-parse HEAD 2>&1)  diff sha256: $(git -C "$mt" diff 2>/dev/null | sha256sum 2>/dev/null | cut -c1-64)"
    dec_sha=$(sha256sum "$decisions" 2>/dev/null || shasum -a 256 "$decisions" 2>/dev/null)
    echo "DECISIONS  $decisions  sha256: ${dec_sha%% *}"
    if [ -n "${DRY_RUN_MANIFEST:-}" ] && [ -f "${DRY_RUN_MANIFEST:-}" ]; then
      drm_sha=$(sha256sum "$DRY_RUN_MANIFEST" 2>/dev/null || shasum -a 256 "$DRY_RUN_MANIFEST" 2>/dev/null)
      echo "DRY_RUN_MANIFEST  $DRY_RUN_MANIFEST  sha256: ${drm_sha%% *}"
    fi
    "$PY" -c 'import sys, torch; print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)' 2>&1
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>&1
    echo "--- pip freeze"
    "$PY" -m pip freeze 2>&1
  } >> "$SFT/results/e06_box.txt"

  MT="$mt" bash "$HERE/probe_run.sh"
  local rc=$?

  say "decode and keep outputs with sha256 (newstest2014, heldout_un, and FLORES+ devtest if present)"
  local drc=1
  if [ -s "$SFT/configs/phase0_e06/run_stage2.sh" ]; then
    local dec_args=(
      "$HERE/e06_decode.py"
      --mt-root "$mt"
      --runner "$SFT/configs/phase0_e06/run_stage2.sh"
      --lr-scale "$LR"
      --baseline-ckpt "$ckpt"
      --baseline-config "$SFT/configs/sft_base_enfr.yaml"
      --controls-dir "$DATA"
      --out "$SFT/results/e06_outputs"
      --probe-tsv "$SFT/results/e06_probe.tsv"
      --probe-name "$PROBE"
      --max-src-tokens 254
      --jobs "$eval_jobs"
    )
    if [ "${#FLORES_ARGS[@]}" -gt 0 ]; then
      dec_args+=("${FLORES_ARGS[@]}")
    else
      echo "  (FLORES+ devtest not configured/present; decoding newstest2014 and heldout_un only)"
    fi
    PYTHONPATH="$mt" "$PY" "${dec_args[@]}"
    drc=$?
  else
    echo "  skipping decode: $SFT/configs/phase0_e06/run_stage2.sh does not exist"
  fi

  say "apply the pre-stated outcomes"
  "$PY" "$HERE/e06_report.py" --results "$SFT/results/e06_probe.tsv" \
    --logdir "$SFT/logs/phase0_e06" --expect-seeds 5 \
    | tee "$SFT/results/e06_report.txt"
  local rrc=${PIPESTATUS[0]}
  echo "E06 probe_run rc=$rc  decode rc=$drc  report rc=$rrc"
  [ "$rc" -eq 0 ] && [ "$drc" -eq 0 ] && [ "$rrc" -eq 0 ]
}

main 2>&1 | tee -a "$CONSOLE"
status=${PIPESTATUS[0]}

# Everything that makes the result auditable lives in untracked or ignored paths on this box
# and dies with it. Pack it, whatever the status, and print the hash to check after copying.
cd "$SFT" || exit 1
items=()
for p in data/phase0_e06 logs/phase0_e06 logs/e06_console.log configs/phase0_e06 \
         results/e06_probe.tsv results/e06_probe.meta.json results/e06_probe.partial.tsv \
         results/e06_probe.partial.meta.json results/e06_report.txt results/e06_box.txt \
         results/e06_outputs results/.e03_collect_cache.json results/filtered_tests; do
  [ -e "$p" ] && items+=("$p")
done
extra=()
for f in sft_rev.txt mt_rev.txt pip_freeze_env.txt accept_base.log accept_valid_bleu.txt; do
  [ -e "$WORK/$f" ] && extra+=("$f")
done
ART="$SFT/results/e06_artifacts.tar.gz"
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
  echo "PACKING FAILED: copy data/phase0_e06, logs/, configs/phase0_e06 and results/ by hand"
  [ "$status" -eq 0 ] && status=1
fi
exit "$status"
