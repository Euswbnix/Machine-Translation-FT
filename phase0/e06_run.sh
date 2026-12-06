#!/bin/bash
# E0.6: nine UN sets, 5 seeds each (45 runs), all on ONE machine in one session at lr_scale 1.0.
# Pre-registered in phase0/prereg_drafts.md, section E0.6 + phase0/e06_decisions.json.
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
#
# Always required (with registered defaults and pinned sha256):
#   DECISIONS         decisions JSON (default: $HERE/e06_decisions.json)
#   DRY_RUN_MANIFEST  registered dry_run_manifest.json
#                     (default: $HERE/next/e06_dryrun_20261205/dry_run_manifest.json)
#   FLORES_SRC / FLORES_REF (or FLORES_DIR, or $DATA/flores_devtest.{en,fr})
#                     plain-text FLORES+ devtest .en/.fr files (author handles access; no script
#                     handles credentials; .jsonl refused; ALLOW_NO_FLORES=1 opts out with warning)
#
# Optional environment variables:
#   ALLOW_UNPINNED=1  tests only: allow DECISIONS / DRY_RUN_MANIFEST sha256 mismatch (logged loudly)
#   ALLOW_NO_FLORES=1 opt out of FLORES+ devtest decoding (prints warning)
#   QE_TSV / NEWS_EN / REF_LEX   optional descriptive inputs passed to e06_build.py if set
#   GPUS / EVAL_JOBS / MT / SFT / PY / DATA / CKPT   paths and parallelism
#
#   SRC=... E05_DIR=... PRETRAIN_EN=... PRETRAIN_FR=... FLORES_DIR=... \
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
DECISIONS_SHA256="3d0d016bf4f0378e0aa39b8af128689a2685445cd30398d89c8317bdfdbc7602"
DRY_RUN_MANIFEST_SHA256="89dc68796dc324f9c52f1c0faa1fb825cb73bbc377ebdc06ad64cd7e13e625d9"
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
  # Sets global FLORES_ARGS=(--flores-src ... --flores-ref ...) if FLORES+ devtest is present.
  # FLORES+ devtest is part of the registered evaluation: refuse unless the two plain-text files
  # are found, or ALLOW_NO_FLORES=1 is set explicitly.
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

main() {
  local mt="${MT:-$WORK/Machine_translation}" free
  local ckpt="${CKPT:-ckpt_hf/enfr_base_v1.1_averaged.pt}"
  local eval_jobs="${EVAL_JOBS:-${GPUS:-1}}"
  local decisions="${DECISIONS:-$HERE/e06_decisions.json}"
  local dry_run_manifest="${DRY_RUN_MANIFEST:-$HERE/next/e06_dryrun_20261205/dry_run_manifest.json}"
  local dec_sha="" drm_sha="" unpinned_note=""

  # Registered sha256 pins for decisions and dry-run manifest (always required).
  [ -s "$decisions" ] || { echo "REFUSED: MISSING DECISIONS file: $decisions"; return 1; }
  [ -s "$dry_run_manifest" ] || { echo "REFUSED: MISSING DRY_RUN_MANIFEST file: $dry_run_manifest"; return 1; }
  dec_sha=$(file_sha256 "$decisions") || { echo "REFUSED: cannot hash DECISIONS file: $decisions"; return 1; }
  drm_sha=$(file_sha256 "$dry_run_manifest") || { echo "REFUSED: cannot hash DRY_RUN_MANIFEST file: $dry_run_manifest"; return 1; }
  if [ "$dec_sha" != "$DECISIONS_SHA256" ]; then
    if [ "${ALLOW_UNPINNED:-0}" = "1" ]; then
      unpinned_note="${unpinned_note}WARNING: ALLOW_UNPINNED=1 — DECISIONS sha256 ${dec_sha} != registered ${DECISIONS_SHA256} (${decisions})"$'\n'
      echo "WARNING: ALLOW_UNPINNED=1 — DECISIONS sha256 $dec_sha != registered $DECISIONS_SHA256 ($decisions)"
    else
      echo "REFUSED: DECISIONS ($decisions) sha256 $dec_sha != registered $DECISIONS_SHA256 (set ALLOW_UNPINNED=1 for tests only)"
      return 1
    fi
  fi
  if [ "$drm_sha" != "$DRY_RUN_MANIFEST_SHA256" ]; then
    if [ "${ALLOW_UNPINNED:-0}" = "1" ]; then
      unpinned_note="${unpinned_note}WARNING: ALLOW_UNPINNED=1 — DRY_RUN_MANIFEST sha256 ${drm_sha} != registered ${DRY_RUN_MANIFEST_SHA256} (${dry_run_manifest})"$'\n'
      echo "WARNING: ALLOW_UNPINNED=1 — DRY_RUN_MANIFEST sha256 $drm_sha != registered $DRY_RUN_MANIFEST_SHA256 ($dry_run_manifest)"
    else
      echo "REFUSED: DRY_RUN_MANIFEST ($dry_run_manifest) sha256 $drm_sha != registered $DRY_RUN_MANIFEST_SHA256 (set ALLOW_UNPINNED=1 for tests only)"
      return 1
    fi
  fi
  if [ "${ALLOW_UNPINNED:-0}" = "1" ] && [ -z "$unpinned_note" ]; then
    unpinned_note="WARNING: ALLOW_UNPINNED=1 was set (DECISIONS and DRY_RUN_MANIFEST hashes matched registered pins)"$'\n'
    echo "WARNING: ALLOW_UNPINNED=1 was set (DECISIONS and DRY_RUN_MANIFEST hashes matched registered pins)"
  fi

  if ! "$PY" "$HERE/e06_build.py" --verify --dir "$DATA"; then
    : "${SRC:?SRC=<dir with ft_topk.*, ft_random.* (.en .fr .source) and heldout_un.*> is needed to build the E0.6 sets}"
    : "${E05_DIR:?E05_DIR=<E0.5 finished data directory (read-only)> is needed to build the E0.6 sets}"
    : "${PRETRAIN_EN:?PRETRAIN_EN=<path to v1.1 train.clean.en> is needed to build the E0.6 sets}"
    : "${PRETRAIN_FR:?PRETRAIN_FR=<path to v1.1 train.clean.fr (required by od2_rule=c2)> is needed to build the E0.6 sets}"
    resolve_flores || return 1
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
      --expect-sha256-from "$dry_run_manifest"
    )
    [ -n "${QE_TSV:-}" ] && build_args+=(--qe-tsv "$QE_TSV")
    [ -n "${NEWS_EN:-}" ] && build_args+=(--news-en "$NEWS_EN")
    [ -n "${REF_LEX:-}" ] && build_args+=(--ref-lex "$REF_LEX")
    "$PY" "${build_args[@]}" || { echo "e06_build FAILED"; return 1; }
    "$PY" "$HERE/e06_build.py" --verify --dir "$DATA" || { echo "the build did not verify"; return 1; }
  else
    resolve_flores || return 1
  fi

  # Even when $DATA already passed --verify, confirm every file in dry_run_manifest matches $DATA/manifest.json.
  verify_data_against_dry_run "$DATA" "$dry_run_manifest" || return 1

  # Upfront disk check counting finished runs strictly per condition and seed at LR=$LR.
  local done_e06=0 root=""
  if [ -s "$SFT/configs/phase0_e06/matrix.json" ]; then
    root=$("$PY" -c 'import json, sys; print((json.load(open(sys.argv[1], encoding="utf-8")).get("controls_sha") or "")[:12])' "$SFT/configs/phase0_e06/matrix.json" 2>/dev/null)
  fi
  local conds seed_list c s
  IFS=',' read -r -a conds <<< "$CONDITIONS"
  IFS=',' read -r -a seed_list <<< "$SEEDS"
  local total_e06=$(( ${#conds[@]} * ${#seed_list[@]} ))
  if [ -n "$root" ] && [ -d "$mt/checkpoints/phase0/$root" ]; then
    for c in "${conds[@]}"; do
      for s in "${seed_list[@]}"; do
        [ -f "$mt/checkpoints/phase0/$root/${c}_lr${LR}_s${s}_st2/final.pt" ] && done_e06=$(( done_e06 + 1 ))
      done
    done
  fi
  local rem=$(( total_e06 > done_e06 ? total_e06 - done_e06 : 0 ))
  local need_gb=$(( rem * 3 + 10 ))
  free=$(df -Pk "$mt" 2>/dev/null | awk 'NR==2 {print int($4 / 1048576)}')
  if [ -n "$free" ] && [ "$free" -lt "$need_gb" ]; then
    echo "NOT ENOUGH DISK: $free GB free under $mt; E0.6 needs about $need_gb GB ($rem runs remaining x 3 GB + 10)"
    return 1
  fi

  # Which code, on which machine, produced the runs: appended on every invocation, so a
  # resumed session shows up as a second entry instead of overwriting the first.
  {
    echo "===== $(date -Is) on $(hostname) ====="
    echo "SFT  $(git -C "$SFT" rev-parse HEAD 2>&1)  tracked diff sha256: $(git -C "$SFT" diff HEAD 2>/dev/null | sha256sum 2>/dev/null | cut -c1-64)  status: $(git -C "$SFT" status --porcelain 2>/dev/null | tr '\n' ';')"
    echo "MT   $(git -C "$mt" rev-parse HEAD 2>&1)  diff sha256: $(git -C "$mt" diff 2>/dev/null | sha256sum 2>/dev/null | cut -c1-64)"
    echo "DECISIONS  $decisions  sha256: $dec_sha"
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
  } >> "$SFT/results/e06_box.txt"

  MT="$mt" bash "$HERE/probe_run.sh"
  local rc=$?

  local drc=1 src_rc=1 rrc=1
  if [ "$rc" -ne 0 ]; then
    echo "SKIPPING e06_decode.py: probe_run.sh failed (rc=$rc)"
    echo "SKIPPING e06_secondary.py: decode was skipped because probe_run.sh failed (rc=$rc)"
  else
    say "decode and keep outputs with sha256 (newstest2014, heldout_un, and FLORES+ devtest)"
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
        echo "  WARNING: ALLOW_NO_FLORES=1 — FLORES+ devtest skipped; decoding newstest2014 and heldout_un only"
      fi
      PYTHONPATH="$mt" "$PY" "${dec_args[@]}"
      drc=$?
    else
      echo "  SKIPPING e06_decode.py: $SFT/configs/phase0_e06/run_stage2.sh does not exist"
    fi

    if [ "$drc" -eq 0 ]; then
      say "compute CPU secondary metrics (chrF, chrF++, ForgetGenUse; reported only, decides nothing)"
      "$PY" "$HERE/e06_secondary.py" \
        --outputs-dir "$SFT/results/e06_outputs" \
        --data-dir "$DATA" \
        --out "$SFT/results/e06_secondary.json" \
        | tee "$SFT/results/e06_secondary.txt"
      src_rc=${PIPESTATUS[0]}
    else
      echo "SKIPPING e06_secondary.py: e06_decode.py failed or was skipped (drc=$drc)"
    fi
  fi

  if [ "$rc" -ne 0 ]; then
    echo "SKIPPING e06_report.py: probe_run.sh failed (rc=$rc)"
  else
    say "apply the pre-stated outcomes"
    "$PY" "$HERE/e06_report.py" --results "$SFT/results/e06_probe.tsv" \
      --logdir "$SFT/logs/phase0_e06" --expect-seeds 5 \
      | tee "$SFT/results/e06_report.txt"
    rrc=${PIPESTATUS[0]}
  fi
  echo "E06 probe_run rc=$rc  decode rc=$drc  secondary rc=$src_rc  report rc=$rrc"
  [ "$rc" -eq 0 ] && [ "$drc" -eq 0 ] && [ "$src_rc" -eq 0 ] && [ "$rrc" -eq 0 ]
}

main 2>&1 | tee -a "$CONSOLE"
status=${PIPESTATUS[0]}

# Everything that makes the result auditable lives in untracked or ignored paths on this box
# and dies with it. Pack it, whatever the status, and print the hash to check after copying.
cd "$SFT" || exit 1
items=()
data_args=()
if [ -e "$DATA" ]; then
  d_clean="${DATA%/}"
  data_dir_parent="$(cd "$(dirname "$d_clean")" && pwd)"
  data_base="$(basename "$d_clean")"
  data_abs="$data_dir_parent/$data_base"
  sft_abs="$(cd "$SFT" && pwd)"
  case "$data_abs" in
    "$sft_abs"/*) items+=("${data_abs#$sft_abs/}") ;;
    *) data_args=(-C "$data_dir_parent" "$data_base") ;;
  esac
fi
for p in logs/phase0_e06 logs/e06_console.log configs/phase0_e06 \
         results/e06_probe.tsv results/e06_probe.meta.json results/e06_probe.partial.tsv \
         results/e06_probe.partial.meta.json results/e06_report.txt results/e06_box.txt \
         results/e06_outputs results/e06_secondary.json results/e06_secondary.txt \
         results/e06_secondary_forgetgenuse results/.e03_collect_cache.json results/filtered_tests; do
  [ -e "$p" ] && items+=("$p")
done
extra=()
for f in sft_rev.txt mt_rev.txt pip_freeze_env.txt accept_base.log accept_valid_bleu.txt; do
  [ -e "$WORK/$f" ] && extra+=("$f")
done
ART="$SFT/results/e06_artifacts.tar.gz"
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
  echo "PACKING FAILED: copy $DATA, logs/, configs/phase0_e06 and results/ by hand"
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
