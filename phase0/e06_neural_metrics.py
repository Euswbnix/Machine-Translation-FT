#!/usr/bin/env python3
"""E0.6 / E0.6-LR neural secondary metrics on GPU: COMET-22 (flagged) and MetricX-24.

Decision 11 (prereg_e06.md):
  - COMET-22 (default model: Unbabel/wmt22-comet-da; reference-based; higher is better) —
    FLAGGED because it belongs to the same model family (Unbabel COMET) as the QE selector.
  - MetricX-24 (default model: google/metricx-24-hybrid-large-v2p6 with tokenizer
    google/mt5-xl; reference-based, max_input_length=1536; lower is better, error score
    in [0, 25]; system score = mean of segment predictions).
  Both are REPORTED ONLY and DECIDE NOTHING; BLEU on newstest2014 stays the deciding measure.

Assumed packages and interfaces:
  - unbabel-comet >= 2.2.0: comet.download_model (or local checkpoint path),
    comet.load_from_checkpoint, model.predict([{"src": ..., "mt": ..., "ref": ...}],
    batch_size=..., gpus=1) returning .system_score and .scores.
  - google-research/metricx (metricx24.predict):
    python -m metricx24.predict --tokenizer <tok> --model_name_or_path <model>
      --max_input_length 1536 --batch_size 1 --input_file <in.jsonl> --output_file <out.jsonl>
    Input JSONL lines: {"source": ..., "hypothesis": ..., "reference": ...}
    Output JSONL lines: {"prediction": <float>, ...}
    System score = arithmetic mean of segment predictions.
  Because unbabel-comet and metricx24 often require incompatible transformers/torch pins,
  --metricx-python allows running MetricX-24 in a separate virtualenv, and --skip-comet /
  --skip-metricx allow running one metric at a time (preserving the skipped metric's scores
  when --out already exists for the same outputs_manifest.json).

Usage:
  python phase0/e06_neural_metrics.py --outputs-dir results/e06_outputs \\
      --out results/e06_neural_metrics.json [--gpu 0] [--metricx-python /path/to/metricx/python]
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_stats import mean_sd  # noqa: E402

DEFAULT_COMET_MODEL = "Unbabel/wmt22-comet-da"
DEFAULT_METRICX_MODEL = "google/metricx-24-hybrid-large-v2p6"
DEFAULT_METRICX_TOKENIZER = "google/mt5-xl"
DEFAULT_METRICX_MAX_INPUT_LENGTH = 1536

DISK_TO_DRAFT = {
    "ft_un_div": "ft_un_div",
    "ft_un_rep": "ft_un_rep",
    "ft_un_random": "ft_un_random",
    "ft_un_r0": "R0",
    "ft_un_a_narrow": "A_narrow",
    "ft_un_div_narrow": "div_narrow",
    "ft_un_rep_dedup": "rep_dedup",
    "ft_un_div_dd": "div_dd",
    "ft_un_div_narrow_dd": "div_narrow_dd",
}
SET_ORDER = (
    "baseline",
    "ft_un_div",
    "ft_un_rep",
    "ft_un_random",
    "R0",
    "A_narrow",
    "div_narrow",
    "rep_dedup",
    "div_dd",
    "div_narrow_dd",
)
SEED_ORDER = {"42": 0, "1": 1, "2": 2, "3": 3, "4": 4}
COMET_FLAG = "FLAGGED: same model family (Unbabel COMET) as the QE selector; reported only, decides nothing."


def die(msg: str) -> None:
    sys.exit(f"REFUSED: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8", newline="\n") as f:
        return [ln[:-1] if ln.endswith("\n") else ln for ln in f]


def canon(cond: str) -> str:
    return DISK_TO_DRAFT.get(cond, cond)


def seed_sort_key(seed: str) -> tuple[int, str]:
    if seed in SEED_ORDER:
        return (SEED_ORDER[seed], seed)
    try:
        return (100 + int(seed), seed)
    except ValueError:
        return (10_000, seed)


def cond_sort_key(c: str) -> tuple[int, str]:
    return (SET_ORDER.index(c) if c in SET_ORDER else 999, c)


def summarize(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "mean": None, "sd": None}
    m, sd = mean_sd(vals)
    return {"n": len(vals), "mean": m, "sd": None if math.isnan(sd) else sd}


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fmt_msd(s: dict | None, digits: int = 4) -> str:
    if not s or s.get("mean") is None:
        return "-"
    m, sd = s["mean"], s["sd"]
    if sd is None:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f}±{sd:.{digits}f}"


def resolve_testset_file(out_dir: Path, raw_path: str, ts: str, ext: str) -> Path:
    p = Path(raw_path)
    if not p.is_absolute():
        cand = (out_dir / p).resolve()
        if cand.is_file():
            return cand
        die(f"{ts}: missing {ext} file ({cand}, from manifest path {raw_path!r})")
    local = (out_dir / "testsets" / f"{ts}.{ext}").resolve()
    if local.is_file():
        return local
    if p.is_file():
        return p.resolve()
    die(f"{ts}: missing {ext} file (checked {local} and {p})")


def parse_metricx_predictions(path: Path, expected_count: int) -> tuple[list[float] | None, str | None]:
    preds: list[float] = []
    try:
        lines = read_lines(path)
    except OSError as exc:
        return None, f"cannot read {path}: {exc}"
    for lineno, ln in enumerate(lines, 1):
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            val = float(rec["prediction"])
        except (ValueError, KeyError, TypeError) as exc:
            return None, f"{path}:{lineno}: cannot parse prediction: {exc}"
        if not math.isfinite(val):
            return None, f"{path}:{lineno}: non-finite prediction {val!r}"
        preds.append(val)
    if len(preds) != expected_count:
        return None, f"{path}: got {len(preds)} predictions for {expected_count} input segments"
    return preds, None


def extract_prev_scores(prev: dict | None, metric_key: str,
                        expected_shas: dict[tuple[str, str], str]) -> dict[tuple[str, str], float]:
    out_scores: dict[tuple[str, str], float] = {}
    if not prev:
        return out_scores
    for ts, ts_info in (prev.get("testsets") or {}).items():
        if not isinstance(ts_info, dict):
            continue
        for c_info in (ts_info.get("sets") or {}).values():
            if not isinstance(c_info, dict):
                continue
            for s in c_info.get("seeds") or []:
                if not isinstance(s, dict):
                    continue
                run_name = s.get("run")
                val = s.get(metric_key)
                if run_name is None or val is None:
                    continue
                exp_sha = expected_shas.get((ts, run_name))
                if exp_sha is not None and s.get("hyp_sha256") != exp_sha:
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval):
                    out_scores[(ts, run_name)] = fval
    return out_scores


def score_comet(ts_data: dict[str, dict], by_ts_cond: dict[str, dict[str, list[dict]]],
                model_id: str, batch_size: int, allow_cpu: bool):
    try:
        import torch
    except ImportError as exc:
        die(f"COMET-22 requires torch: {exc}")
    if not allow_cpu and not torch.cuda.is_available():
        die("COMET-22 requires a CUDA GPU (torch.cuda.is_available() is False; pass --allow-cpu to override)")
    try:
        import comet
        from comet import download_model, load_from_checkpoint
    except ImportError as exc:
        die(f"COMET-22 requires unbabel-comet (assumed >= 2.2.0): {exc}")

    model_p = Path(model_id).expanduser()
    if model_p.is_file():
        ckpt_path = str(model_p.resolve())
    elif model_id.endswith(".ckpt"):
        die(f"COMET-22 checkpoint file not found: {model_p}")
    else:
        ckpt_path = download_model(model_id)
    model = load_from_checkpoint(ckpt_path)
    gpus = 0 if allow_cpu else 1

    scores: dict[tuple[str, str], float] = {}
    try:
        for ts, td in ts_data.items():
            src_lines, ref_lines = td["src_lines"], td["ref_lines"]
            for c in sorted(by_ts_cond[ts].keys(), key=cond_sort_key):
                for e in sorted(by_ts_cond[ts][c], key=lambda x: seed_sort_key(x["seed"])):
                    data = [{"src": s, "mt": h, "ref": r}
                            for s, h, r in zip(src_lines, e["hyp_lines"], ref_lines)]
                    pred = model.predict(data, batch_size=batch_size, gpus=gpus)
                    seg = getattr(pred, "scores", None)
                    if seg is None and isinstance(pred, dict):
                        seg = pred.get("scores")
                    if (seg is None and isinstance(pred, (tuple, list)) and len(pred) >= 1
                            and hasattr(pred[0], "__len__") and not isinstance(pred[0], (str, bytes))):
                        seg = pred[0]
                    if seg is not None:
                        if len(seg) != len(data):
                            die(f"COMET-22 {ts} {e['run']}: got {len(seg)} segment scores for {len(data)} inputs")
                        for idx, sval in enumerate(seg):
                            try:
                                fval = float(sval)
                            except (TypeError, ValueError) as exc:
                                die(f"COMET-22 {ts} {e['run']} segment {idx}: non-numeric score {sval!r}: {exc}")
                            if not math.isfinite(fval):
                                die(f"COMET-22 {ts} {e['run']} segment {idx}: non-finite score {fval!r}")
                    sys_score = getattr(pred, "system_score", None)
                    if sys_score is None and isinstance(pred, dict):
                        sys_score = pred.get("system_score")
                    if sys_score is None and isinstance(pred, (tuple, list)) and len(pred) >= 2:
                        sys_score = pred[1]
                    if sys_score is None:
                        if seg is None or len(seg) == 0:
                            die(f"unexpected COMET predict() return shape: {type(pred)}")
                        sys_score = sum(float(x) for x in seg) / len(seg)
                    try:
                        sys_val = float(sys_score)
                    except (TypeError, ValueError) as exc:
                        die(f"COMET-22 {ts} {e['run']}: non-numeric system_score {sys_score!r}: {exc}")
                    if not math.isfinite(sys_val):
                        die(f"COMET-22 {ts} {e['run']}: non-finite system_score {sys_val!r}")
                    scores[(ts, e["run"])] = sys_val
                    print(f"  [COMET-22] {ts:14s} {e['run']:34s} {sys_val:.4f}", flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {
        "model": model_id,
        "mode": "reference-based",
        "checkpoint_path": str(ckpt_path),
        "comet_version": getattr(comet, "__version__", "unknown"),
        "torch_version": getattr(torch, "__version__", "unknown"),
        "batch_size": batch_size,
        "direction": "higher is better",
        "system_score": "as returned by unbabel-comet",
        "flag": COMET_FLAG,
    }
    return scores, meta


def score_metricx(ts_data: dict[str, dict], by_ts_cond: dict[str, dict[str, list[dict]]],
                  model_id: str, tokenizer_id: str, max_input_length: int, batch_size: int,
                  metricx_python: str, gpu: str, allow_cpu: bool, work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ}
    if allow_cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = gpu
        chk = subprocess.run(
            [metricx_python, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
            capture_output=True, text=True, encoding="utf-8", env=env,
        )
        if chk.returncode != 0:
            die(f"MetricX-24 requires a CUDA GPU under {metricx_python} (pass --allow-cpu to override)")

    scores: dict[tuple[str, str], float] = {}
    logs: dict[str, str] = {}
    reused_sets: list[str] = []
    for ts, td in ts_data.items():
        src_lines, ref_lines = td["src_lines"], td["ref_lines"]
        n_seg = len(src_lines)
        in_jsonl = work_dir / f"metricx_{ts}_in.jsonl"
        out_jsonl = work_dir / f"metricx_{ts}_out.jsonl"
        meta_file = work_dir / f"metricx_{ts}.meta.json"
        log_file = work_dir / f"metricx_{ts}.log"
        tmp_in = work_dir / f"metricx_{ts}_in.jsonl.tmp"
        tmp_out = work_dir / f"metricx_{ts}_out.jsonl.tmp"
        slices: list[tuple[str, int, int]] = []
        offset = 0
        with open(tmp_in, "w", encoding="utf-8", newline="\n") as f:
            for c in sorted(by_ts_cond[ts].keys(), key=cond_sort_key):
                for e in sorted(by_ts_cond[ts][c], key=lambda x: seed_sort_key(x["seed"])):
                    for s, h, r in zip(src_lines, e["hyp_lines"], ref_lines):
                        f.write(json.dumps({"source": s, "hypothesis": h, "reference": r},
                                           ensure_ascii=False) + "\n")
                    slices.append((e["run"], offset, offset + n_seg))
                    offset += n_seg
        new_in_sha = sha256_file(tmp_in)

        preds: list[float] | None = None
        reused = False
        if in_jsonl.is_file() and out_jsonl.is_file() and sha256_file(in_jsonl) == new_in_sha:
            meta_ok = True
            if meta_file.is_file():
                try:
                    prev_m = json.loads(meta_file.read_text(encoding="utf-8"))
                    meta_ok = (
                        prev_m.get("in_sha256") == new_in_sha
                        and prev_m.get("model") == model_id
                        and prev_m.get("tokenizer") == tokenizer_id
                        and prev_m.get("max_input_length") == max_input_length
                    )
                except (OSError, ValueError):
                    meta_ok = False
            if meta_ok:
                cand_preds, _err = parse_metricx_predictions(out_jsonl, offset)
                if cand_preds is not None:
                    preds = cand_preds
                    reused = True

        if reused and preds is not None:
            tmp_in.unlink(missing_ok=True)
            reused_sets.append(ts)
            if log_file.is_file():
                logs[ts] = str(log_file)
            print(f"  [MetricX-24] reusing {out_jsonl.name} for {ts}: {offset:,} segments ({len(slices)} systems)",
                  flush=True)
        else:
            os.replace(tmp_in, in_jsonl)
            tmp_out.unlink(missing_ok=True)
            # One model load per test set across all runs
            cmd = [
                metricx_python, "-m", "metricx24.predict",
                "--tokenizer", tokenizer_id,
                "--model_name_or_path", model_id,
                "--max_input_length", str(max_input_length),
                "--batch_size", str(batch_size),
                "--input_file", str(in_jsonl),
                "--output_file", str(tmp_out),
            ]
            print(f"  [MetricX-24] scoring {ts}: {offset:,} segments ({len(slices)} systems); log -> {log_file}",
                  flush=True)
            with open(log_file, "w", encoding="utf-8", newline="\n") as lf:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            logs[ts] = str(log_file)
            if proc.returncode != 0 or not tmp_out.is_file():
                tmp_out.unlink(missing_ok=True)
                tail = ""
                if log_file.is_file():
                    tail = log_file.read_text(encoding="utf-8", errors="replace")[-800:]
                die(f"metricx24.predict failed on {ts} (rc={proc.returncode}; see {log_file}):\n{tail}")

            preds, err = parse_metricx_predictions(tmp_out, offset)
            if preds is None:
                tmp_out.unlink(missing_ok=True)
                die(err or f"invalid MetricX output {tmp_out}")
            os.replace(tmp_out, out_jsonl)
            atomic_write_json(meta_file, {
                "testset": ts,
                "in_sha256": new_in_sha,
                "out_sha256": sha256_file(out_jsonl),
                "segments": offset,
                "model": model_id,
                "tokenizer": tokenizer_id,
                "max_input_length": max_input_length,
            })

        for run_name, start, end in slices:
            sys_score = sum(preds[start:end]) / (end - start)
            scores[(ts, run_name)] = sys_score
            print(f"  [MetricX-24] {ts:14s} {run_name:34s} {sys_score:.4f}", flush=True)

    meta = {
        "model": model_id,
        "tokenizer": tokenizer_id,
        "mode": "reference-based (source, hypothesis, reference; not QE)",
        "max_input_length": max_input_length,
        "batch_size": batch_size,
        "python": metricx_python,
        "direction": "lower is better (error score in [0, 25]; system score = mean of segment predictions)",
        "work_dir": str(work_dir),
        "logs": logs,
        "reused_testsets": reused_sets,
    }
    return scores, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs-dir", required=True, type=Path,
                    help="directory containing outputs_manifest.json and .hyp files from e06_decode.py")
    ap.add_argument("--out", required=True, type=Path, help="output JSON path")
    ap.add_argument("--testsets", default=None,
                    help="comma list of test sets to score (default: all test sets in outputs_manifest.json)")
    ap.add_argument("--comet-model", default=DEFAULT_COMET_MODEL)
    ap.add_argument("--comet-batch-size", type=int, default=64)
    ap.add_argument("--metricx-model", default=DEFAULT_METRICX_MODEL)
    ap.add_argument("--metricx-tokenizer", default=DEFAULT_METRICX_TOKENIZER)
    ap.add_argument("--metricx-max-input-length", type=int, default=DEFAULT_METRICX_MAX_INPUT_LENGTH)
    ap.add_argument("--metricx-batch-size", type=int, default=1)
    ap.add_argument("--metricx-python", default=sys.executable,
                    help="Python executable with metricx24 installed (default: current interpreter)")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="directory for MetricX-24 JSONL files (default: <out_stem>_metricx_work)")
    ap.add_argument("--gpu", default="0", help="single CUDA_VISIBLE_DEVICES index (default: 0)")
    ap.add_argument("--skip-comet", action="store_true")
    ap.add_argument("--skip-metricx", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow overwriting an existing --out JSON written for a different manifest")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="override GPU check and set CUDA_VISIBLE_DEVICES='' (debugging only)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="score even if outputs_manifest.json says complete=false")
    a = ap.parse_args(argv)

    if a.skip_comet and a.skip_metricx:
        die("nothing to run: both --skip-comet and --skip-metricx were set")

    if "," in a.gpu:
        die(f"--gpu must name a single GPU (got {a.gpu!r}; comma-separated values are not supported)")

    if a.allow_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

    out_dir = a.outputs_dir.expanduser().resolve()
    mp = out_dir / "outputs_manifest.json"
    if not mp.is_file():
        die(f"missing {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not manifest.get("complete") and not a.allow_incomplete:
        die(f"{mp} has complete=false (pass --allow-incomplete to score partial outputs)")

    manifest_sha = sha256_file(mp)
    probe = manifest.get("probe") if manifest.get("probe") is not None else "e06"
    lr_scale = manifest.get("lr_scale")
    experiment = "E0.6-LR" if str(probe).startswith("e06lr") else "E0.6"

    out_path = a.out.expanduser().resolve()
    prev_doc: dict | None = None
    if out_path.exists():
        loaded_prev = None
        try:
            obj = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                loaded_prev = obj
        except (OSError, ValueError):
            loaded_prev = None
        same_manifest = (
            loaded_prev is not None
            and loaded_prev.get("outputs_manifest_sha256") == manifest_sha
        )
        if same_manifest:
            if not a.overwrite:
                prev_doc = loaded_prev
        elif not a.overwrite:
            die(f"{out_path} already exists for a different outputs_manifest.json "
                f"(pass --overwrite to replace it)")

    all_ts = list(manifest.get("testsets", {}).keys())
    if not all_ts:
        die(f"{mp} lists no testsets")
    testsets = (list(dict.fromkeys(t.strip() for t in a.testsets.split(",") if t.strip()))
                if a.testsets is not None else all_ts)
    if not testsets:
        die("--testsets resolved to an empty list")
    unknown = [t for t in testsets if t not in manifest["testsets"]]
    if unknown:
        die(f"testsets not in {mp}: {', '.join(unknown)}")

    ts_data: dict[str, dict] = {}
    for ts in testsets:
        tm = manifest["testsets"][ts]
        src_p = resolve_testset_file(out_dir, tm["src"], ts, "en")
        ref_p = resolve_testset_file(out_dir, tm["ref"], ts, "fr")
        s_sha, r_sha = sha256_file(src_p), sha256_file(ref_p)
        if s_sha != tm["src_sha256"] or r_sha != tm["ref_sha256"]:
            die(f"{ts}: src/ref sha256 mismatch against manifest")
        s_lines, r_lines = read_lines(src_p), read_lines(ref_p)
        if len(s_lines) != tm["lines"] or len(r_lines) != tm["lines"]:
            die(f"{ts}: line count mismatch against manifest")
        ts_data[ts] = {"src_path": src_p, "ref_path": ref_p, "src_sha256": s_sha, "ref_sha256": r_sha,
                       "src_lines": s_lines, "ref_lines": r_lines, "lines": tm["lines"]}

    by_ts_cond: dict[str, dict[str, list[dict]]] = {ts: collections.defaultdict(list) for ts in testsets}
    for row in manifest.get("rows", []):
        ts = row["testset"]
        if ts not in by_ts_cond:
            continue
        hyp_p = out_dir / row["hyp"]
        if not hyp_p.is_file():
            die(f"missing hypothesis file {hyp_p}")
        h_sha = sha256_file(hyp_p)
        if h_sha != row["hyp_sha256"]:
            die(f"{hyp_p}: sha256 mismatch against manifest")
        h_lines = read_lines(hyp_p)
        if len(h_lines) != ts_data[ts]["lines"]:
            die(f"{hyp_p}: {len(h_lines)} lines, expected {ts_data[ts]['lines']}")
        c = canon(row["condition"])
        by_ts_cond[ts][c].append({
            "run": row["run"],
            "condition": c,
            "raw_condition": row["condition"],
            "seed": str(row["seed"]),
            "hyp_name": row["hyp"],
            "hyp_sha256": h_sha,
            "hyp_lines": h_lines,
        })

    for ts in testsets:
        if not by_ts_cond[ts]:
            die(f"{ts}: no hypothesis rows in {mp}")

    expected_shas = {
        (ts, e["run"]): e["hyp_sha256"]
        for ts in testsets
        for entries in by_ts_cond[ts].values()
        for e in entries
    }

    if a.skip_comet:
        comet_scores = extract_prev_scores(prev_doc, "comet22", expected_shas)
        comet_meta = prev_doc.get("comet22") if prev_doc else None
    else:
        comet_scores, comet_meta = score_comet(
            ts_data, by_ts_cond, a.comet_model, a.comet_batch_size, a.allow_cpu
        )

    if a.skip_metricx:
        metricx_scores = extract_prev_scores(prev_doc, "metricx24", expected_shas)
        metricx_meta = prev_doc.get("metricx24") if prev_doc else None
    else:
        work_dir = (a.work_dir.expanduser().resolve() if a.work_dir
                    else (out_path.parent / f"{out_path.stem}_metricx_work"))
        metricx_scores, metricx_meta = score_metricx(
            ts_data, by_ts_cond, a.metricx_model, a.metricx_tokenizer,
            a.metricx_max_input_length, a.metricx_batch_size, a.metricx_python,
            a.gpu, a.allow_cpu, work_dir,
        )

    prev_ts_map = (prev_doc.get("testsets") or {}) if prev_doc else {}
    ordered_out_ts = [t for t in all_ts if t in testsets or t in prev_ts_map]
    for t in prev_ts_map:
        if t not in ordered_out_ts:
            ordered_out_ts.append(t)

    results_out: dict[str, dict] = {}
    for ts in ordered_out_ts:
        if ts not in testsets:
            results_out[ts] = prev_ts_map[ts]
            continue
        ts_sets: dict[str, dict] = {}
        for c in sorted(by_ts_cond[ts].keys(), key=cond_sort_key):
            entries = sorted(by_ts_cond[ts][c], key=lambda x: seed_sort_key(x["seed"]))
            per_seed = []
            for e in entries:
                per_seed.append({
                    "run": e["run"],
                    "seed": e["seed"],
                    "hyp": e["hyp_name"],
                    "hyp_sha256": e["hyp_sha256"],
                    "comet22": comet_scores.get((ts, e["run"])),
                    "metricx24": metricx_scores.get((ts, e["run"])),
                })
            ts_sets[c] = {
                "raw_condition": entries[0]["raw_condition"],
                "seeds": per_seed,
                "summary": {
                    "comet22": summarize([x["comet22"] for x in per_seed if x["comet22"] is not None]),
                    "metricx24": summarize([x["metricx24"] for x in per_seed if x["metricx24"] is not None]),
                },
            }
        results_out[ts] = {
            "src": str(ts_data[ts]["src_path"]),
            "ref": str(ts_data[ts]["ref_path"]),
            "src_sha256": ts_data[ts]["src_sha256"],
            "ref_sha256": ts_data[ts]["ref_sha256"],
            "lines": ts_data[ts]["lines"],
            "sets": ts_sets,
        }

    doc = {
        "experiment": experiment,
        "probe": probe,
        "lr_scale": lr_scale,
        "deciding": False,
        "note": ("GPU neural secondary metrics (Decision 11): reported only and decide nothing; "
                 "BLEU on newstest2014 decides. COMET-22 is FLAGGED (same family as the QE selector)."),
        "outputs_dir": str(out_dir),
        "outputs_manifest_sha256": manifest_sha,
        "comet22": comet_meta,
        "metricx24": metricx_meta,
        "testsets": results_out,
    }
    atomic_write_json(out_path, doc)

    print(f"\n{experiment} NEURAL SECONDARY METRICS (GPU; REPORTED ONLY, DECIDES NOTHING)")
    print(f"  probe / lr_scale  : {probe} / {lr_scale}")
    if comet_meta:
        print(f"  COMET-22   : {comet_meta.get('model')} (reference-based, higher is better) — {COMET_FLAG}")
    if metricx_meta:
        print(f"  MetricX-24 : {metricx_meta.get('model')} / {metricx_meta.get('tokenizer')} "
              f"(reference-based, max_input_length={metricx_meta.get('max_input_length')}, "
              f"lower is better, error in [0, 25])")
    for ts in testsets:
        print(f"\n=== {ts} ({ts_data[ts]['lines']} lines) ===")
        print(f"  {'set':<16s} {'n':>2s}  {'COMET-22*':>16s}  {'MetricX-24 (↓)':>16s}")
        print("  " + "-" * 58)
        for c, info in results_out[ts]["sets"].items():
            sm = info["summary"]
            n_val = sm["comet22"]["n"] or sm["metricx24"]["n"]
            print(f"  {c:<16s} {n_val:2d}  {fmt_msd(sm['comet22'], 4):>16s}  "
                  f"{fmt_msd(sm['metricx24'], 4):>16s}")
    if comet_meta:
        print(f"\n* {COMET_FLAG}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
