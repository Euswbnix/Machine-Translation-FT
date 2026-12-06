#!/usr/bin/env python3
"""E0.6 neural secondary metrics on GPU: COMET-22 (flagged) and MetricX-24.

UNTESTED IN THIS ENVIRONMENT (no GPU, no unbabel-comet / metricx24 packages, no network).
Smoke-test on the GPU box before relying on it for the rental run.

OPEN DECISION 11 (decisions_brief.md):
  - COMET-22 (default model: Unbabel/wmt22-comet-da; higher is better) — FLAGGED because it
    belongs to the same model family (Unbabel COMET) as the QE selector.
  - MetricX-24 (default model: google/metricx-24-hybrid-large-v2p6 with tokenizer
    google/mt5-xl; lower is better, error score in [0, 25]).
  Both are REPORTED ONLY and DECIDE NOTHING; BLEU on newstest2014 stays the deciding measure.

Assumed packages and interfaces:
  - unbabel-comet >= 2.2.0: comet.download_model, comet.load_from_checkpoint,
    model.predict([{"src": ..., "mt": ..., "ref": ...}], batch_size=..., gpus=1)
    returning .system_score and .scores.
  - google-research/metricx (metricx24.predict):
    python -m metricx24.predict --tokenizer <tok> --model_name_or_path <model>
      --max_input_length 1536 --batch_size 1 --input_file <in.jsonl> --output_file <out.jsonl>
    Input JSONL lines: {"source": ..., "hypothesis": ..., "reference": ...}
    Output JSONL lines: {"prediction": <float>, ...}
    System score = arithmetic mean of segment predictions.
  Because unbabel-comet and metricx24 often require incompatible transformers/torch pins,
  --metricx-python allows running MetricX-24 in a separate virtualenv, and --skip-comet /
  --skip-metricx allow running one metric at a time.

Usage:
  python phase0/e06_neural_metrics.py --outputs-dir results/e06_outputs \\
      --out results/e06_neural_metrics.json [--gpu 0] [--metricx-python /path/to/metricx/python]
"""
from __future__ import annotations

import argparse
import collections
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

    ckpt_path = download_model(model_id)
    model = load_from_checkpoint(ckpt_path)
    gpus = 0 if allow_cpu else 1

    scores: dict[tuple[str, str], float] = {}
    for ts, td in ts_data.items():
        src_lines, ref_lines = td["src_lines"], td["ref_lines"]
        for c in sorted(by_ts_cond[ts].keys(), key=cond_sort_key):
            for e in sorted(by_ts_cond[ts][c], key=lambda x: seed_sort_key(x["seed"])):
                data = [{"src": s, "mt": h, "ref": r}
                        for s, h, r in zip(src_lines, e["hyp_lines"], ref_lines)]
                pred = model.predict(data, batch_size=batch_size, gpus=gpus)
                sys_score = getattr(pred, "system_score", None)
                if sys_score is None and isinstance(pred, dict):
                    sys_score = pred.get("system_score")
                if sys_score is None:
                    seg = getattr(pred, "scores", None)
                    if seg is None and isinstance(pred, (tuple, list)):
                        seg = pred[0]
                    if seg is None:
                        die(f"unexpected COMET predict() return shape: {type(pred)}")
                    sys_score = sum(float(x) for x in seg) / len(seg)
                scores[(ts, e["run"])] = float(sys_score)
                print(f"  [COMET-22] {ts:14s} {e['run']:34s} {float(sys_score):.4f}", flush=True)
    meta = {
        "model": model_id,
        "checkpoint_path": str(ckpt_path),
        "comet_version": getattr(comet, "__version__", "unknown"),
        "torch_version": getattr(torch, "__version__", "unknown"),
        "batch_size": batch_size,
        "direction": "higher is better",
        "flag": COMET_FLAG,
    }
    return scores, meta


def score_metricx(ts_data: dict[str, dict], by_ts_cond: dict[str, dict[str, list[dict]]],
                  model_id: str, tokenizer_id: str, max_input_length: int, batch_size: int,
                  metricx_python: str, gpu: str, allow_cpu: bool, work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ}
    if not allow_cpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu
        chk = subprocess.run(
            [metricx_python, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
            capture_output=True, text=True, env=env,
        )
        if chk.returncode != 0:
            die(f"MetricX-24 requires a CUDA GPU under {metricx_python} (pass --allow-cpu to override)")

    scores: dict[tuple[str, str], float] = {}
    for ts, td in ts_data.items():
        src_lines, ref_lines = td["src_lines"], td["ref_lines"]
        n_seg = len(src_lines)
        in_jsonl = work_dir / f"metricx_{ts}_in.jsonl"
        out_jsonl = work_dir / f"metricx_{ts}_out.jsonl"
        tmp_in = work_dir / f"metricx_{ts}_in.jsonl.tmp"
        tmp_out = work_dir / f"metricx_{ts}_out.jsonl.tmp"
        tmp_out.unlink(missing_ok=True)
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
        os.replace(tmp_in, in_jsonl)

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
        print(f"  [MetricX-24] scoring {ts}: {offset:,} segments ({len(slices)} systems)...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0 or not tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
            die(f"metricx24.predict failed on {ts}:\n{(proc.stdout + proc.stderr)[-800:]}")

        preds: list[float] = []
        for lineno, ln in enumerate(read_lines(tmp_out), 1):
            if not ln:
                continue
            try:
                rec = json.loads(ln)
                val = float(rec["prediction"])
            except (ValueError, KeyError, TypeError) as exc:
                tmp_out.unlink(missing_ok=True)
                die(f"{tmp_out}:{lineno}: cannot parse prediction: {exc}")
            if not math.isfinite(val):
                tmp_out.unlink(missing_ok=True)
                die(f"{tmp_out}:{lineno}: non-finite prediction {val!r}")
            preds.append(val)
        if len(preds) != offset:
            tmp_out.unlink(missing_ok=True)
            die(f"{tmp_out}: got {len(preds)} predictions for {offset} input segments")
        os.replace(tmp_out, out_jsonl)

        for run_name, start, end in slices:
            sys_score = sum(preds[start:end]) / (end - start)
            scores[(ts, run_name)] = sys_score
            print(f"  [MetricX-24] {ts:14s} {run_name:34s} {sys_score:.4f}", flush=True)

    meta = {
        "model": model_id,
        "tokenizer": tokenizer_id,
        "max_input_length": max_input_length,
        "batch_size": batch_size,
        "python": metricx_python,
        "direction": "lower is better (error score in [0, 25]; system score = mean of segment predictions)",
        "work_dir": str(work_dir),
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
    ap.add_argument("--metricx-max-input-length", type=int, default=1536)
    ap.add_argument("--metricx-batch-size", type=int, default=1)
    ap.add_argument("--metricx-python", default=sys.executable,
                    help="Python executable with metricx24 installed (default: current interpreter)")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="directory for MetricX-24 JSONL files (default: <out_stem>_metricx_work)")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES index (default: 0)")
    ap.add_argument("--skip-comet", action="store_true")
    ap.add_argument("--skip-metricx", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="override GPU check (debugging only)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="score even if outputs_manifest.json says complete=false")
    a = ap.parse_args(argv)

    if a.skip_comet and a.skip_metricx:
        die("nothing to run: both --skip-comet and --skip-metricx were set")

    if not a.allow_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

    out_dir = a.outputs_dir.expanduser().resolve()
    mp = out_dir / "outputs_manifest.json"
    if not mp.is_file():
        die(f"missing {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not manifest.get("complete") and not a.allow_incomplete:
        die(f"{mp} has complete=false (pass --allow-incomplete to score partial outputs)")

    all_ts = list(manifest.get("testsets", {}).keys())
    if not all_ts:
        die(f"{mp} lists no testsets")
    testsets = ([t.strip() for t in a.testsets.split(",") if t.strip()]
                if a.testsets else all_ts)
    unknown = [t for t in testsets if t not in manifest["testsets"]]
    if unknown:
        die(f"testsets not in {mp}: {', '.join(unknown)}")

    ts_data: dict[str, dict] = {}
    for ts in testsets:
        tm = manifest["testsets"][ts]
        src_p, ref_p = Path(tm["src"]), Path(tm["ref"])
        if not src_p.is_file() or not ref_p.is_file():
            die(f"{ts}: missing src ({src_p}) or ref ({ref_p})")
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

    comet_scores, comet_meta = ({}, None)
    if not a.skip_comet:
        comet_scores, comet_meta = score_comet(
            ts_data, by_ts_cond, a.comet_model, a.comet_batch_size, a.allow_cpu
        )

    metricx_scores, metricx_meta = ({}, None)
    if not a.skip_metricx:
        work_dir = (a.work_dir.expanduser().resolve() if a.work_dir
                    else (a.out.expanduser().resolve().parent / f"{a.out.stem}_metricx_work"))
        metricx_scores, metricx_meta = score_metricx(
            ts_data, by_ts_cond, a.metricx_model, a.metricx_tokenizer,
            a.metricx_max_input_length, a.metricx_batch_size, a.metricx_python,
            a.gpu, a.allow_cpu, work_dir,
        )

    results_out: dict[str, dict] = {}
    for ts in testsets:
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
        "experiment": "E0.6",
        "deciding": False,
        "untested": True,
        "note": ("GPU neural secondary metrics (OD 11): reported only and decide nothing; "
                 "BLEU on newstest2014 decides. COMET-22 is FLAGGED (same family as the QE selector)."),
        "outputs_dir": str(out_dir),
        "outputs_manifest_sha256": sha256_file(mp),
        "comet22": comet_meta,
        "metricx24": metricx_meta,
        "testsets": results_out,
    }
    atomic_write_json(a.out.expanduser().resolve(), doc)

    print("\nE0.6 NEURAL SECONDARY METRICS (GPU; REPORTED ONLY, DECIDES NOTHING)")
    if comet_meta:
        print(f"  COMET-22   : {comet_meta['model']} (higher is better) — {COMET_FLAG}")
    if metricx_meta:
        print(f"  MetricX-24 : {metricx_meta['model']} / {metricx_meta['tokenizer']} "
              f"(lower is better, error in [0, 25])")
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
    print(f"wrote {a.out.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
