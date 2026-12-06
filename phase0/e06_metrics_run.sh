#!/bin/bash
# Score GPU neural secondary metrics (COMET-22 + MetricX-24, Decision 11) for every outputs
# directory present among results/e06_outputs, results/e06lr015_outputs, results/e06lr04_outputs
# under $SFT.
#
# Required environment variables:
#   METRICX_PY   path to executable Python with metricx24 installed (refused if unset/non-executable)
#
# Optional environment variables:
#   NGPU         max parallel jobs, one GPU each (default: 4)
#   PY           Python executable with unbabel-comet + torch installed
#   SFT          repository root (default: parent of phase0/)
#
# One job per (outputs directory, test set), calling phase0/e06_neural_metrics.py with:
#   --testsets <ts> --gpu <n> --out results/<probe>_neural_<ts>.json
# Each job writes stdout+stderr to results/<probe>_neural_<ts>.log.
# Jobs whose --out is already complete for the same outputs_manifest.json are skipped on rerun.
# A failed job does not stop the others; failed jobs are listed at the end and exit status is non-zero.
# At the end, JSON and log files are packed into results/e06_metrics_artifacts.tar.gz with its sha256.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SFT="${SFT:-$(cd "$HERE/.." && pwd)}"
export PY="${PY:-$(command -v python || command -v python3 || echo python)}"
NGPU="${NGPU:-4}"
mkdir -p "$SFT/logs" "$SFT/results"
CONSOLE="$SFT/logs/e06_metrics_console.log"
say() { printf '\n>>> %s %s\n' "$(date -Is)" "$*"; }

resolve_exec() {
  local bin="$1" p
  if [ -f "$bin" ] && [ -x "$bin" ]; then
    case "$bin" in
      /*) printf '%s\n' "$bin" ;;
      *)  printf '%s/%s\n' "$(cd "$(dirname "$bin")" && pwd)" "$(basename "$bin")" ;;
    esac
    return 0
  fi
  p=$(command -v "$bin" 2>/dev/null || true)
  if [ -n "$p" ] && [ -f "$p" ] && [ -x "$p" ]; then
    case "$p" in
      /*) printf '%s\n' "$p" ;;
      *)  printf '%s/%s\n' "$(cd "$(dirname "$p")" && pwd)" "$(basename "$p")" ;;
    esac
    return 0
  fi
  return 1
}

if [ -z "${METRICX_PY:-}" ]; then
  echo "REFUSED: METRICX_PY is unset (set METRICX_PY=/path/to/metricx/python)" >&2
  exit 2
fi
METRICX_PY_RESOLVED=$(resolve_exec "$METRICX_PY")
if [ $? -ne 0 ] || [ -z "$METRICX_PY_RESOLVED" ]; then
  echo "REFUSED: METRICX_PY=$METRICX_PY is not an executable file" >&2
  exit 2
fi
METRICX_PY="$METRICX_PY_RESOLVED"

PY_RESOLVED=$(resolve_exec "$PY")
if [ $? -ne 0 ] || [ -z "$PY_RESOLVED" ]; then
  echo "REFUSED: PY=$PY is not an executable file" >&2
  exit 2
fi
PY="$PY_RESOLVED"

if ! [[ "$NGPU" =~ ^[1-9][0-9]*$ ]]; then
  echo "REFUSED: NGPU must be a positive integer (got '$NGPU')" >&2
  exit 2
fi

if [ ! -f "$HERE/e06_neural_metrics.py" ]; then
  echo "REFUSED: missing $HERE/e06_neural_metrics.py" >&2
  exit 2
fi

list_manifest_jobs() {
  local manifest_path="$1" fallback_probe="$2"
  "$PY" - "$manifest_path" "$fallback_probe" <<'PYEOF'
import json
import sys
from pathlib import Path

mp = Path(sys.argv[1])
fallback = sys.argv[2]
doc = json.loads(mp.read_text(encoding="utf-8"))
probe = doc.get("probe") or fallback
testsets = list((doc.get("testsets") or {}).keys())
if not testsets:
    sys.exit(f"no testsets listed in {mp}")
for ts in testsets:
    print(f"{probe}\t{ts}")
PYEOF
}

is_job_complete() {
  local out_json="$1" manifest_path="$2" ts="$3"
  [ -s "$out_json" ] || return 1
  [ -s "$manifest_path" ] || return 1
  "$PY" - "$out_json" "$manifest_path" "$ts" <<'PYEOF'
import hashlib
import json
import math
import sys
from pathlib import Path

out_p, man_p, ts = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
try:
    doc = json.loads(out_p.read_text(encoding="utf-8"))
    man = json.loads(man_p.read_text(encoding="utf-8"))
except (OSError, ValueError):
    sys.exit(1)

if not isinstance(doc, dict) or not isinstance(man, dict):
    sys.exit(1)

h = hashlib.sha256()
with open(man_p, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
if doc.get("outputs_manifest_sha256") != h.hexdigest():
    sys.exit(1)

if not isinstance(doc.get("comet22"), dict) or not isinstance(doc.get("metricx24"), dict):
    sys.exit(1)

ts_doc = (doc.get("testsets") or {}).get(ts)
if not isinstance(ts_doc, dict):
    sys.exit(1)

want = {}
for row in man.get("rows") or []:
    if row.get("testset") == ts:
        want[row["run"]] = row["hyp_sha256"]
if not want:
    sys.exit(1)

got = {}
for c_info in (ts_doc.get("sets") or {}).values():
    if not isinstance(c_info, dict):
        continue
    for s in c_info.get("seeds") or []:
        if not isinstance(s, dict):
            continue
        run_name = s.get("run")
        if run_name is not None:
            got[run_name] = s

if set(got.keys()) != set(want.keys()):
    sys.exit(1)

for run_name, exp_sha in want.items():
    s = got[run_name]
    if s.get("hyp_sha256") != exp_sha:
        sys.exit(1)
    for key in ("comet22", "metricx24"):
        v = s.get(key)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            sys.exit(1)

sys.exit(0)
PYEOF
}

pid_done() {
  local pid="$1" rc_file="$2" st
  [ -f "$rc_file" ] && return 0
  kill -0 "$pid" 2>/dev/null || return 0
  st=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d '[:space:]')
  case "$st" in
    ""|Z*) return 0 ;;
  esac
  return 1
}

main() {
  cd "$SFT" || { echo "REFUSED: cannot cd to SFT=$SFT"; return 1; }

  STATUS_DIR=$(mktemp -d "$SFT/logs/.e06_metrics_slots.XXXXXX")
  if [ $? -ne 0 ] || [ -z "$STATUS_DIR" ]; then
    echo "REFUSED: cannot create slot status directory under $SFT/logs"
    return 1
  fi
  trap '[ -n "${STATUS_DIR:-}" ] && rm -rf "$STATUS_DIR"' EXIT

  say "discovering outputs directories under $SFT/results (NGPU=$NGPU, PY=$PY, METRICX_PY=$METRICX_PY)"

  local found_dirs=0
  local job_dirs=()
  local job_probes=()
  local job_testsets=()
  local failed_jobs=()

  local pair default_probe rel_dir out_dir mp manifest_lines lrc probe ts
  for pair in "e06:results/e06_outputs" "e06lr015:results/e06lr015_outputs" "e06lr04:results/e06lr04_outputs"; do
    default_probe="${pair%%:*}"
    rel_dir="${pair#*:}"
    out_dir="$SFT/$rel_dir"
    if [ ! -d "$out_dir" ]; then
      echo "  (skipping absent $rel_dir)"
      continue
    fi
    found_dirs=$(( found_dirs + 1 ))
    mp="$out_dir/outputs_manifest.json"
    if [ ! -f "$mp" ]; then
      say "FAILED: $rel_dir exists but is missing outputs_manifest.json"
      failed_jobs+=("$rel_dir (missing outputs_manifest.json)")
      continue
    fi
    manifest_lines=$(list_manifest_jobs "$mp" "$default_probe" 2>&1)
    lrc=$?
    if [ "$lrc" -ne 0 ] || [ -z "$manifest_lines" ]; then
      say "FAILED: cannot read testsets from $mp: $manifest_lines"
      failed_jobs+=("$rel_dir (unreadable outputs_manifest.json, rc=$lrc)")
      continue
    fi
    while IFS=$'\t' read -r probe ts; do
      [ -z "$ts" ] && continue
      job_dirs+=("$out_dir")
      job_probes+=("$probe")
      job_testsets+=("$ts")
    done <<< "$manifest_lines"
  done

  if [ "$found_dirs" -eq 0 ]; then
    echo "REFUSED: none of results/e06_outputs, results/e06lr015_outputs, results/e06lr04_outputs exist under $SFT"
    rm -rf "$STATUS_DIR"
    return 2
  fi

  local slot_pid=()
  local slot_label=()
  local slot_log=()
  local g
  for (( g=0; g<NGPU; g++ )); do
    slot_pid[$g]=""
    slot_label[$g]=""
    slot_log[$g]=""
  done

  reap_finished() {
    local sg spid rc_file jrc
    for (( sg=0; sg<NGPU; sg++ )); do
      spid="${slot_pid[$sg]}"
      [ -z "$spid" ] && continue
      rc_file="$STATUS_DIR/slot_${sg}.rc"
      if pid_done "$spid" "$rc_file"; then
        wait "$spid"
        jrc=$?
        rm -f "$rc_file"
        if [ "$jrc" -ne 0 ]; then
          say "FAILED (rc=$jrc): ${slot_label[$sg]} (gpu $sg; log: ${slot_log[$sg]})"
          failed_jobs+=("${slot_label[$sg]} (rc=$jrc, log=${slot_log[$sg]})")
        else
          say "DONE: ${slot_label[$sg]} (gpu $sg)"
        fi
        slot_pid[$sg]=""
        slot_label[$sg]=""
        slot_log[$sg]=""
      fi
    done
  }

  local free_gpu=""
  acquire_gpu() {
    local sg
    while true; do
      reap_finished
      for (( sg=0; sg<NGPU; sg++ )); do
        if [ -z "${slot_pid[$sg]}" ]; then
          free_gpu="$sg"
          return 0
        fi
      done
      sleep 1
    done
  }

  local idx total_jobs="${#job_dirs[@]}"
  local ran_count=0 skipped_count=0
  local out_json log_file label rc_file
  say "queued $total_jobs (outputs_dir, testset) job(s) across at most $NGPU GPU(s)"

  for (( idx=0; idx<total_jobs; idx++ )); do
    out_dir="${job_dirs[$idx]}"
    probe="${job_probes[$idx]}"
    ts="${job_testsets[$idx]}"
    out_json="results/${probe}_neural_${ts}.json"
    log_file="results/${probe}_neural_${ts}.log"
    label="${probe}/${ts}"

    if is_job_complete "$out_json" "$out_dir/outputs_manifest.json" "$ts"; then
      say "SKIP (already complete for current manifest): $label -> $out_json"
      skipped_count=$(( skipped_count + 1 ))
      continue
    fi

    acquire_gpu
    g="$free_gpu"
    rc_file="$STATUS_DIR/slot_${g}.rc"
    rm -f "$rc_file"
    say "START (gpu $g): $label -> $out_json (log: $log_file)"
    (
      "$PY" "$HERE/e06_neural_metrics.py" \
        --outputs-dir "$out_dir" \
        --testsets "$ts" \
        --gpu "$g" \
        --out "$out_json" \
        --metricx-python "$METRICX_PY" \
        > "$log_file" 2>&1
      jrc=$?
      printf '%s\n' "$jrc" > "${rc_file}.tmp" && mv -f "${rc_file}.tmp" "$rc_file"
      exit "$jrc"
    ) &
    slot_pid[$g]=$!
    slot_label[$g]="$label"
    slot_log[$g]="$log_file"
    ran_count=$(( ran_count + 1 ))
  done

  # Wait for all remaining active jobs
  local spid jrc
  for (( g=0; g<NGPU; g++ )); do
    spid="${slot_pid[$g]}"
    [ -z "$spid" ] && continue
    wait "$spid"
    jrc=$?
    rm -f "$STATUS_DIR/slot_${g}.rc"
    if [ "$jrc" -ne 0 ]; then
      say "FAILED (rc=$jrc): ${slot_label[$g]} (gpu $g; log: ${slot_log[$g]})"
      failed_jobs+=("${slot_label[$g]} (rc=$jrc, log=${slot_log[$g]})")
    else
      say "DONE: ${slot_label[$g]} (gpu $g)"
    fi
    slot_pid[$g]=""
    slot_label[$g]=""
    slot_log[$g]=""
  done

  rm -rf "$STATUS_DIR"

  say "summary: total=$total_jobs ran=$ran_count skipped=$skipped_count failed=${#failed_jobs[@]}"
  if [ "${#failed_jobs[@]}" -gt 0 ]; then
    echo "FAILED JOBS (${#failed_jobs[@]}):"
    local fj
    for fj in "${failed_jobs[@]}"; do
      echo "  - $fj"
    done
    return 1
  fi
  return 0
}

main 2>&1 | tee -a "$CONSOLE"
status=${PIPESTATUS[0]}

cd "$SFT" || exit 1
items=()
for p in results/*_neural_*.json results/*_neural_*.log logs/e06_metrics_console.log; do
  [ -e "$p" ] && items+=("$p")
done
ART="$SFT/results/e06_metrics_artifacts.tar.gz"
packed=1
if [ "${#items[@]}" -gt 0 ]; then
  tar -czf "$ART" --exclude='*.tmp' "${items[@]}" && packed=0
fi
if [ "$packed" -eq 0 ]; then
  sum=$(sha256sum "$ART" 2>/dev/null || shasum -a 256 "$ART")
  printf '\n>>> %s artifacts: %s\n    sha256 %s\n    copy it off this box and check the hash BEFORE the box is destroyed\n' \
    "$(date -Is)" "$ART" "${sum%% *}"
else
  echo "PACKING FAILED: copy results/*_neural_*.json and results/*_neural_*.log by hand"
  [ "$status" -eq 0 ] && status=1
fi
exit "$status"
