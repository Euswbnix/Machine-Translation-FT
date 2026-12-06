#!/bin/bash
# E0.6-LR: the UN triple (ft_un_div, ft_un_rep, ft_un_random) at lr_scale 0.15 and 0.4,
# 5 seeds each (30 runs total, ~12 GPU-hours), reusing the verified E0.6 data directory
# read-only. Separate section and tag (phase0/prereg_drafts.md, section E0.6-LR;
# phase0/e06_decisions.json, Decision 17); does not change any E0.6 reading.
#
#   FLORES_DIR=... GPUS=4 bash phase0/e06_lr_run.sh
#
# Environment variables:
#   DATA              verified E0.6 data directory, read-only (default: $SFT/data/phase0_e06)
#   DRY_RUN_MANIFEST  registered dry_run_manifest.json used to verify $DATA/manifest.json
#                     (default: $HERE/next/e06_dryrun_20261205/dry_run_manifest.json)
#   FLORES_SRC / FLORES_REF (or FLORES_DIR, or $DATA/flores_devtest.{en,fr})
#                     plain-text FLORES+ devtest .en/.fr files (.jsonl refused;
#                     ALLOW_NO_FLORES=1 opts out with warning)
#   E06_LR1_RESULTS   optional E0.6 lr_scale=1.0 probe TSV for the descriptive three-point table
#                     (default: $SFT/results/e06_probe.tsv if present; if set explicitly, must exist
#                     and be non-empty)
#   ALLOW_UNPINNED=1  tests only: allow DRY_RUN_MANIFEST sha256 mismatch (logged loudly)
#   ALLOW_NO_FLORES=1 opt out of FLORES+ devtest decoding (prints warning)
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
DRY_RUN_MANIFEST_SHA256="89dc68796dc324f9c52f1c0faa1fb825cb73bbc377ebdc06ad64cd7e13e625d9"
LAST_PROBE_RC=1
LAST_DECODE_RC=1
LAST_SEC_RC=1
say() { printf '\n>>> %s %s\n' "$(date -Is)" "$*"; }

file_sha256() {
  "$PY" -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}

verify_data_against_dry_run() {
  local data_dir="$1" dry_man="$2"
  "$PY" -c '
import json, sys
from pathlib import Path

dm_path, pm_path = Path(sys.argv[1]), Path(sys.argv[2])
try:
    dm = json.loads(dm_path.read_text(encoding="utf-8"))
    pm = json.loads(pm_path.read_text(encoding="utf-8"))
except (OSError, ValueError) as exc:
    print(f"REFUSED: cannot read manifest ({exc})")
    raise SystemExit(1)
d_written = dm.get("written")
d_sha = dm.get("sha256")
p_sha = pm.get("sha256")
if (not isinstance(d_written, list) or len(d_written) < 2
        or not isinstance(d_sha, dict) or not isinstance(p_sha, dict)):
    print("REFUSED: dry-run manifest or data manifest has invalid written/sha256 table")
    raise SystemExit(1)
want = [x for x in d_written[:-1] if x != "NOT_FOR_TRAINING"]
if not want:
    print("REFUSED: dry-run manifest lists no data files to verify")
    raise SystemExit(1)
bad = [
    x for x in want
    if not isinstance(d_sha.get(x), str) or not d_sha.get(x) or p_sha.get(x) != d_sha.get(x)
]
if bad:
    print(f"REFUSED: {pm_path} sha256 disagrees with {dm_path} on: " + ", ".join(bad))
    raise SystemExit(1)
' "$dry_man" "$data_dir/manifest.json"
}

resolve_flores() {
  FLORES_ARGS=()
  local fsrc="${FLORES_SRC:-}" fref="${FLORES_REF:-}"
  if [ -n "$fsrc" ] || [ -n "$fref" ]; then
    if [ -z "$fsrc" ] || [ -z "$fref" ]; then
      echo "REFUSED: set BOTH FLORES_SRC and FLORES_REF (only one was set)"
      return 1
    fi
    case "$fsrc" in
      *.jsonl|*.JSONL)
        echo "REFUSED: FLORES_SRC ($fsrc) ends in .jsonl; extract plain-text devtest.{en,fr} with phase0/e06_flores_text.py first"
        return 1
        ;;
    esac
    case "$fref" in
      *.jsonl|*.JSONL)
        echo "REFUSED: FLORES_REF ($fref) ends in .jsonl; extract plain-text devtest.{en,fr} with phase0/e06_flores_text.py first"
        return 1
        ;;
    esac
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
      echo "REFUSED: FLORES_DIR=$FLORES_DIR does not contain plain-text devtest.{en,fr} or flores_devtest.{en,fr} (extract .jsonl with phase0/e06_flores_text.py first, or set FLORES_SRC and FLORES_REF)"
      return 1
    fi
  fi
  if [ -s "$DATA/flores_devtest.en" ] && [ -s "$DATA/flores_devtest.fr" ]; then
    FLORES_ARGS=(--flores-src "$DATA/flores_devtest.en" --flores-ref "$DATA/flores_devtest.fr")
    return 0
  fi
  if [ "${ALLOW_NO_FLORES:-0}" = "1" ]; then
    echo "WARNING: ALLOW_NO_FLORES=1 — FLORES+ devtest files not found; proceeding without FLORES+ devtest (deviation from registered evaluation)"
    return 0
  fi
  echo "REFUSED: FLORES+ devtest text files are required for the registered evaluation; set FLORES_DIR (with devtest.{en,fr} or flores_devtest.{en,fr}), or FLORES_SRC and FLORES_REF, or place flores_devtest.{en,fr} in $DATA (set ALLOW_NO_FLORES=1 only to opt out)"
  return 1
}

run_one_rate() {
  local probe="$1" lr="$2" mt="$3" ckpt="$4" eval_jobs="$5"
  say "E0.6-LR pass: PROBE=$probe LR=$lr (15 runs: UN triple x 5 seeds)"
  PROBE="$probe" LR="$lr" MT="$mt" bash "$HERE/probe_run.sh"
  local rc=$?
  local drc=1 src_rc=1
  if [ "$rc" -ne 0 ]; then
    echo "SKIPPING e06_decode.py for $probe (LR=$lr): probe_run.sh failed (rc=$rc)"
    echo "SKIPPING e06_secondary.py for $probe (LR=$lr): decode was skipped because probe_run.sh failed (rc=$rc)"
  else
    say "decode and keep outputs for $probe (LR=$lr)"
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
      else
        echo "  WARNING: ALLOW_NO_FLORES=1 — FLORES+ devtest skipped for $probe; decoding newstest2014 and heldout_un only"
      fi
      PYTHONPATH="$mt" "$PY" "${dec_args[@]}"
      drc=$?
    else
      echo "  SKIPPING e06_decode.py for $probe: $SFT/configs/phase0_${probe}/run_stage2.sh does not exist"
    fi

    if [ "$drc" -eq 0 ]; then
      say "compute CPU secondary metrics for $probe (LR=$lr; reported only, decides nothing)"
      "$PY" "$HERE/e06_secondary.py" \
        --outputs-dir "$SFT/results/${probe}_outputs" \
        --data-dir "$DATA" \
        --out "$SFT/results/${probe}_secondary.json" \
        | tee "$SFT/results/${probe}_secondary.txt"
      src_rc=${PIPESTATUS[0]}
    else
      echo "SKIPPING e06_secondary.py for $probe (LR=$lr): e06_decode.py failed or was skipped (drc=$drc)"
    fi
  fi
  LAST_PROBE_RC=$rc
  LAST_DECODE_RC=$drc
  LAST_SEC_RC=$src_rc
  echo "E0.6-LR $probe (LR=$lr): probe_run rc=$rc  decode rc=$drc  secondary rc=$src_rc"
  [ "$rc" -eq 0 ] && [ "$drc" -eq 0 ] && [ "$src_rc" -eq 0 ]
}

main() {
  local mt="${MT:-$WORK/Machine_translation}" free
  local ckpt="${CKPT:-ckpt_hf/enfr_base_v1.1_averaged.pt}"
  local eval_jobs="${EVAL_JOBS:-${GPUS:-1}}"
  local dry_run_manifest="${DRY_RUN_MANIFEST:-$HERE/next/e06_dryrun_20261205/dry_run_manifest.json}"
  local drm_sha="" unpinned_note=""

  if ! "$PY" "$HERE/e06_build.py" --verify --dir "$DATA"; then
    echo "REFUSED: $DATA is not a verified E0.6 build. Build E0.6 first (phase0/e06_run.sh); e06_lr_run.sh reuses DATA read-only."
    return 1
  fi

  # Verify dry-run manifest sha256 pin and confirm $DATA/manifest.json matches every file in it.
  [ -s "$dry_run_manifest" ] || { echo "REFUSED: MISSING DRY_RUN_MANIFEST file: $dry_run_manifest"; return 1; }
  drm_sha=$(file_sha256 "$dry_run_manifest") || { echo "REFUSED: cannot hash DRY_RUN_MANIFEST file: $dry_run_manifest"; return 1; }
  if [ "$drm_sha" != "$DRY_RUN_MANIFEST_SHA256" ]; then
    if [ "${ALLOW_UNPINNED:-0}" = "1" ]; then
      unpinned_note="WARNING: ALLOW_UNPINNED=1 — DRY_RUN_MANIFEST sha256 ${drm_sha} != registered ${DRY_RUN_MANIFEST_SHA256} (${dry_run_manifest})"$'\n'
      echo "WARNING: ALLOW_UNPINNED=1 — DRY_RUN_MANIFEST sha256 $drm_sha != registered $DRY_RUN_MANIFEST_SHA256 ($dry_run_manifest)"
    else
      echo "REFUSED: DRY_RUN_MANIFEST ($dry_run_manifest) sha256 $drm_sha != registered $DRY_RUN_MANIFEST_SHA256 (set ALLOW_UNPINNED=1 for tests only)"
      return 1
    fi
  elif [ "${ALLOW_UNPINNED:-0}" = "1" ]; then
    unpinned_note="WARNING: ALLOW_UNPINNED=1 was set (DRY_RUN_MANIFEST hash matched registered pin)"$'\n'
    echo "WARNING: ALLOW_UNPINNED=1 was set (DRY_RUN_MANIFEST hash matched registered pin)"
  fi
  verify_data_against_dry_run "$DATA" "$dry_run_manifest" || return 1

  resolve_flores || return 1
  if [ -n "${E06_LR1_RESULTS:-}" ] && [ ! -s "$E06_LR1_RESULTS" ]; then
    echo "REFUSED: E06_LR1_RESULTS is set to '$E06_LR1_RESULTS', which is missing or empty"
    return 1
  fi

  # Upfront disk check for remaining E0.6-LR runs across both rates (strictly per condition, seed, rate).
  local done_lr=0 root=""
  for mjson in "$SFT/configs/phase0_e06lr015/matrix.json" "$SFT/configs/phase0_e06lr04/matrix.json" "$SFT/configs/phase0_e06/matrix.json"; do
    if [ -s "$mjson" ]; then
      root=$("$PY" -c 'import json, sys; print((json.load(open(sys.argv[1], encoding="utf-8")).get("controls_sha") or "")[:12])' "$mjson" 2>/dev/null)
      [ -n "$root" ] && break
    fi
  done
  local conds seed_list c s lr
  IFS=',' read -r -a conds <<< "$CONDITIONS"
  IFS=',' read -r -a seed_list <<< "$SEEDS"
  local total_lr=$(( ${#conds[@]} * ${#seed_list[@]} * 2 ))
  if [ -n "$root" ] && [ -d "$mt/checkpoints/phase0/$root" ]; then
    for lr in 0.15 0.4; do
      for c in "${conds[@]}"; do
        for s in "${seed_list[@]}"; do
          [ -f "$mt/checkpoints/phase0/$root/${c}_lr${lr}_s${s}_st2/final.pt" ] && done_lr=$(( done_lr + 1 ))
        done
      done
    done
  fi
  local rem=$(( total_lr > done_lr ? total_lr - done_lr : 0 ))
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
    echo "DRY_RUN_MANIFEST  $dry_run_manifest  sha256: $drm_sha"
    if [ -n "$unpinned_note" ]; then
      printf '%s' "$unpinned_note"
    fi
    if [ "${#FLORES_ARGS[@]}" -eq 0 ]; then
      echo "WARNING: ALLOW_NO_FLORES=1 — FLORES+ devtest skipped"
    fi
    "$PY" -c 'import sys, torch; print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)' 2>&1
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>&1
    echo "--- pip freeze"
    "$PY" -m pip freeze 2>&1
  } >> "$SFT/results/e06_lr_box.txt"

  run_one_rate e06lr015 0.15 "$mt" "$ckpt" "$eval_jobs"
  local rc015=$? prc015=$LAST_PROBE_RC
  run_one_rate e06lr04 0.4 "$mt" "$ckpt" "$eval_jobs"
  local rc04=$? prc04=$LAST_PROBE_RC

  local rrc=1
  if [ "$prc015" -ne 0 ] || [ "$prc04" -ne 0 ]; then
    echo "SKIPPING e06_report.py --lr: probe_run.sh did not succeed at both rates (e06lr015 probe_run rc=$prc015, e06lr04 probe_run rc=$prc04)"
  else
    say "apply the pre-stated E0.6-LR outcomes"
    local lr1=""
    if [ -n "${E06_LR1_RESULTS:-}" ]; then
      if [ ! -s "$E06_LR1_RESULTS" ]; then
        echo "REFUSED: E06_LR1_RESULTS is set to '$E06_LR1_RESULTS', which is missing or empty"
        rrc=1
      else
        lr1="$E06_LR1_RESULTS"
      fi
    elif [ -s "$SFT/results/e06_probe.tsv" ]; then
      lr1="$SFT/results/e06_probe.tsv"
    fi
    if [ -z "${E06_LR1_RESULTS:-}" ] || [ -n "$lr1" ]; then
      local rep_args=(
        "$HERE/e06_report.py" --lr
        --lr015 "$SFT/results/e06lr015_probe.tsv"
        --lr04 "$SFT/results/e06lr04_probe.tsv"
        --logdir015 "$SFT/logs/phase0_e06lr015"
        --logdir04 "$SFT/logs/phase0_e06lr04"
        --expect-seeds 5
      )
      [ -n "$lr1" ] && rep_args+=(--lr1 "$lr1")
      "$PY" "${rep_args[@]}" | tee "$SFT/results/e06_lr_report.txt"
      rrc=${PIPESTATUS[0]}
    fi
  fi
  echo "E0.6-LR e06lr015 rc=$rc015 (probe=$prc015)  e06lr04 rc=$rc04 (probe=$prc04)  report rc=$rrc"
  [ "$rc015" -eq 0 ] && [ "$rc04" -eq 0 ] && [ "$rrc" -eq 0 ]
}

main 2>&1 | tee -a "$CONSOLE"
status=${PIPESTATUS[0]}

cd "$SFT" || exit 1
items=()
data_args=()
if [ -e "$DATA/manifest.json" ]; then
  d_clean="${DATA%/}"
  data_dir_parent="$(cd "$(dirname "$d_clean")" && pwd)"
  data_base="$(basename "$d_clean")"
  data_abs="$data_dir_parent/$data_base/manifest.json"
  sft_abs="$(cd "$SFT" && pwd)"
  case "$data_abs" in
    "$sft_abs"/*) items+=("${data_abs#$sft_abs/}") ;;
    *) data_args=(-C "$data_dir_parent" "$data_base/manifest.json") ;;
  esac
fi
for p in logs/phase0_e06lr015 logs/phase0_e06lr04 logs/e06_lr_console.log \
         configs/phase0_e06lr015 configs/phase0_e06lr04 \
         results/e06lr015_probe.tsv results/e06lr015_probe.meta.json \
         results/e06lr015_probe.partial.tsv results/e06lr015_probe.partial.meta.json \
         results/e06lr015_outputs results/e06lr015_secondary.json \
         results/e06lr015_secondary.txt results/e06lr015_secondary_forgetgenuse \
         results/e06lr04_probe.tsv results/e06lr04_probe.meta.json \
         results/e06lr04_probe.partial.tsv results/e06lr04_probe.partial.meta.json \
         results/e06lr04_outputs results/e06lr04_secondary.json \
         results/e06lr04_secondary.txt results/e06lr04_secondary_forgetgenuse \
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
if [ "${#items[@]}" -gt 0 ] || [ "${#data_args[@]}" -gt 0 ] || [ "${#extra[@]}" -gt 0 ]; then
  tar_args=(--exclude='*.npz' --exclude='*.tmp')
  if [ "${#items[@]}" -gt 0 ]; then
    tar_args+=("${items[@]}")
  fi
  if [ "${#data_args[@]}" -gt 0 ]; then
    tar_args+=("${data_args[@]}")
  fi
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
cat <<'EOF'

>>> BEFORE RELEASING THIS MACHINE — CHECKLIST:
  1. Verify the artifact tarball sha256 above and copy it off this box.
  2. Run the neural metrics script (phase0/e06_metrics_run.sh, written separately)
     on the decoded outputs for MetricX-24 and COMET-22 (Decision 11).
  3. Copy the neural metrics results off this box and verify their sha256 before
     releasing or destroying the machine.
EOF
exit "$status"
