"""E0.6 / E0.6-LR evaluation scripts: e06_decode.py, e06_secondary.py, e06_neural_metrics.py,
and e06_metrics_run.sh.

Offline tests (no GPU, no network, no model downloads):
  - B1: intermediate manifest writes keep "complete": false (verified mid-run after 1 job)
    and a failed decode or incomplete checkpoint leaves "complete": false;
  - B2: pinned FLORES+ devtest rejects wrong sha256/line count (exit 2) and rejects .jsonl
    both with and without --allow-unpinned-flores; --allow-unpinned-flores accepts plain text
    and is recorded in outputs_manifest.json;
  - B3: duplicate (run, testset) keys are refused (exit 2); resume pre-populates every reused
    row before starting the pool and decodes only missing jobs without clobbering later cached rows;
  - B4: decoded (post-filter) test sets are copied into <out>/testsets/<ts>.{en,fr} and recorded
    as relative paths; e06_secondary.py and e06_neural_metrics.py find them after <out> is moved
    and original test files are deleted, while refusing sha256 tampering;
  - B5: src/ref line-count mismatch exits 2 (both with and without --max-src-tokens); BLEU
    cross-check mismatches print WARNING while keeping exit code unchanged;
  - B6/B7: e06_secondary.py (when sacrebleu is importable; skipped otherwise) records experiment
    (E0.6 vs E0.6-LR), probe, lr_scale, explicit chrF/chrF++ parameters and signatures, and
    ForgetGenUse Eq 1 plus variant tables verified by independent recomputation;
  - B8/B9: stub-module CPU tests of e06_neural_metrics.py (local checkpoint, finite/count checks,
    MetricX log file + JSONL reuse, --testsets, --allow-cpu CUDA_VISIBLE_DEVICES="", comma --gpu
    refused, same-manifest --out merge + --overwrite guard, no "untested" field) and fail-closed
    METRICX_PY checks in e06_metrics_run.sh.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for ln in lines:
            f.write(ln + "\n")


def read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8", newline="\n") as f:
        return [ln[:-1] if ln.endswith("\n") else ln for ln in f]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


STUB_EVAL_BLEU = """import argparse
import json
import os
import sys
from pathlib import Path


def read_lines(p):
    with open(p, encoding="utf-8", newline="\\n") as f:
        return [ln[:-1] if ln.endswith("\\n") else ln for ln in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--beam", default="5")
    ap.add_argument("--length-penalty", default="1.0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt_p = Path(args.ckpt)
    run_tag = "baseline" if ckpt_p.name == "base.pt" else ckpt_p.parent.name
    ts_tag = Path(args.src).stem

    inspect_m = os.environ.get("STUB_INSPECT_MANIFEST")
    inspect_out = os.environ.get("STUB_INSPECT_OUT")
    if inspect_m and inspect_out and Path(inspect_m).is_file():
        doc = json.loads(Path(inspect_m).read_text(encoding="utf-8"))
        rec = {
            "run": run_tag,
            "ts": ts_tag,
            "complete": doc.get("complete"),
            "n_rows": len(doc.get("rows", [])),
        }
        with open(inspect_out, "a", encoding="utf-8", newline="\\n") as f:
            f.write(json.dumps(rec) + "\\n")

    call_log = os.environ.get("STUB_CALL_LOG")
    if call_log:
        with open(call_log, "a", encoding="utf-8", newline="\\n") as f:
            f.write(f"{run_tag}\\t{ts_tag}\\n")

    fail_key = os.environ.get("STUB_FAIL_KEY", "")
    if fail_key and f"{run_tag}:{ts_tag}" == fail_key:
        print(f"simulated decode failure on {fail_key}", file=sys.stderr)
        sys.exit(1)

    srcs = read_lines(Path(args.src))
    refs = read_lines(Path(args.ref))
    assert len(srcs) == len(refs), f"len mismatch {len(srcs)} vs {len(refs)}"

    hyps = []
    for r in refs:
        toks = r.split(" ")
        # Baseline misses "parc" -> "jardin" so Eq 1 differs from per_base_correct
        toks = ["jardin" if t == "parc" else t for t in toks]
        if "ft_un_div" in run_tag:
            toks = ["merle" if t == "oiseau" else t for t in toks]
        elif "ft_un_rep" in run_tag:
            repl = {"chat": "tigre", "oiseau": "merle", "bleu": "vert"}
            toks = [repl.get(t, t) for t in toks]
        hyps.append(" ".join(toks))

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8", newline="\\n") as f:
            for h in hyps:
                f.write(h + "\\n")

    if run_tag == "baseline":
        bleu = 35.00
    elif "ft_un_div" in run_tag:
        bleu = 33.50
    elif "ft_un_rep" in run_tag:
        bleu = 31.25
    else:
        bleu = 30.00
    print(f"BLEU (fr, sacrebleu 13a): {bleu:.2f}")


if __name__ == "__main__":
    main()
"""

NEWS_EN = [
    "the cat sleeps on mat",
    "the dog runs in park",
    "a blue bird sings here",
]
NEWS_FR = [
    "le chat dort sur tapis",
    "le chien court dans parc",
    "un oiseau bleu chante ici",
]
HELDOUT_EN = [
    "the council adopts the motion",
    "the session opens this morning",
]
HELDOUT_FR = [
    "le conseil adopte la motion",
    "la session ouvre ce matin",
]
LONG_ROW_EN = " ".join(f"word{i}" for i in range(15))
LONG_ROW_FR = " ".join(f"mot{i}" for i in range(15))


def make_fixture(root: Path, lr: str = "1", add_long_heldout: bool = False,
                 bad_news_len: bool = False, missing_rep_ckpt: bool = False) -> dict[str, Path]:
    mt = root / "mt"
    ctrl = root / "ctrl"
    shim = root / "shim"
    out = root / "outputs"
    for p in (mt / "scripts", mt / "configs", mt / "ckpt_hf", mt / "data_enfr_v1", ctrl, shim):
        p.mkdir(parents=True, exist_ok=True)

    (shim / "torch.py").write_text(
        "import json\n"
        "def load(path, map_location=None, weights_only=False):\n"
        "    with open(path, encoding='utf-8') as f:\n"
        "        return json.load(f)\n",
        encoding="utf-8",
    )

    (mt / "scripts/eval_bleu.py").write_text(STUB_EVAL_BLEU, encoding="utf-8")
    (mt / "ckpt_hf/base.pt").write_text(
        json.dumps({"global_step": 100000, "applied_target_tokens": 1000}),
        encoding="utf-8",
    )
    base_cfg = mt / "configs/base.yaml"
    base_cfg.write_text(
        json.dumps({"data": {}, "checkpoint": {"dir": "checkpoints/base"}, "training": {"max_steps": 100000}}),
        encoding="utf-8",
    )

    write_lines(mt / "data_enfr_v1/test.en", NEWS_EN)
    write_lines(mt / "data_enfr_v1/test.fr", NEWS_FR[:-1] if bad_news_len else NEWS_FR)

    h_en = list(HELDOUT_EN) + ([LONG_ROW_EN] if add_long_heldout else [])
    h_fr = list(HELDOUT_FR) + ([LONG_ROW_FR] if add_long_heldout else [])
    write_lines(ctrl / "heldout_un.en", h_en)
    write_lines(ctrl / "heldout_un.fr", h_fr)
    write_lines(ctrl / "ft_un_div.en", ["the cat sleeps", "the dog runs"])
    write_lines(ctrl / "ft_un_div.fr", ["le chat dort", "le chien court"])
    write_lines(ctrl / "ft_un_rep.en", ["the cat sleeps", "the cat sleeps"])
    write_lines(ctrl / "ft_un_rep.fr", ["le chat dort", "le chat dort"])
    (ctrl / "manifest.json").write_text(
        json.dumps({
            "heldout_sets": ["heldout_un"],
            "written": [
                "ft_un_div.en", "ft_un_div.fr",
                "ft_un_rep.en", "ft_un_rep.fr",
                "heldout_un.en", "heldout_un.fr",
                "manifest.json",
            ],
        }),
        encoding="utf-8",
    )

    runner_lines = ["#!/bin/bash"]
    for cond in ("ft_un_div", "ft_un_rep"):
        cfg_rel = f"configs/{cond}_lr{lr}.yaml"
        ck_rel = f"checkpoints/{cond}_lr{lr}"
        (mt / cfg_rel).write_text(
            json.dumps({
                "data": {},
                "checkpoint": {"dir": ck_rel},
                "training": {"max_steps": 10000},
            }),
            encoding="utf-8",
        )
        if not (missing_rep_ckpt and cond == "ft_un_rep"):
            ckdir = mt / f"{ck_rel}_s42_st2"
            ckdir.mkdir(parents=True, exist_ok=True)
            (ckdir / "final.pt").write_text(
                json.dumps({"global_step": 10000, "applied_target_tokens": 1000}),
                encoding="utf-8",
            )
        runner_lines.append(
            f"python train.py --config configs/{cond}_lr${{LR}}.yaml --seed 42 --suffix _s42_st2"
        )

    runner = root / "run_stage2.sh"
    write_lines(runner, runner_lines)
    return {
        "mt": mt,
        "ctrl": ctrl,
        "shim": shim,
        "out": out,
        "base_cfg": base_cfg,
        "runner": runner,
    }


def run_decode(ctx, fx: dict[str, Path], extra_args: list[str] | None = None,
               extra_env: dict[str, str] | None = None, lr: str = "1",
               probe_name: str = "e06", jobs: int = 1) -> tuple[int, str]:
    cmd = [
        ctx.PY,
        str(ctx.ROOT / "phase0/e06_decode.py"),
        "--mt-root", str(fx["mt"]),
        "--runner", str(fx["runner"]),
        "--lr-scale", lr,
        "--baseline-ckpt", "ckpt_hf/base.pt",
        "--baseline-config", str(fx["base_cfg"]),
        "--controls-dir", str(fx["ctrl"]),
        "--out", str(fx["out"]),
        "--probe-name", probe_name,
        "--jobs", str(jobs),
    ]
    if extra_args:
        cmd.extend(extra_args)
    py_path = os.pathsep.join(filter(None, [str(fx["shim"]), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "PYTHONPATH": py_path}
    if extra_env:
        env.update(extra_env)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=120, env=env)
    return p.returncode, p.stdout + p.stderr


def suite(ctx):
    d = ctx.d

    # =========================================================================
    # B1: "complete" is true only on final write with all rows and zero failures/incomplete
    # =========================================================================
    fx1 = make_fixture(d / "b1_fail")
    inspect_log = d / "b1_fail/inspect.jsonl"
    calls1 = d / "b1_fail/calls1.log"
    rc, out = run_decode(
        ctx, fx1,
        extra_env={
            "STUB_FAIL_KEY": "ft_un_rep_lr1_s42_st2:newstest2014",
            "STUB_INSPECT_MANIFEST": str(fx1["out"] / "outputs_manifest.json"),
            "STUB_INSPECT_OUT": str(inspect_log),
            "STUB_CALL_LOG": str(calls1),
        },
        jobs=1,
    )
    m1 = json.loads((fx1["out"] / "outputs_manifest.json").read_text(encoding="utf-8"))
    inspected = [json.loads(ln) for ln in read_lines(inspect_log) if ln] if inspect_log.is_file() else []
    ctx.check(
        "B1: mid-run manifest after job 1 has complete=false (killed run cannot look complete)",
        len(inspected) >= 1 and all(r["complete"] is False for r in inspected)
        and any(r["n_rows"] == 1 for r in inspected),
        f"inspected={inspected}",
    )
    ctx.check(
        "B1: one failed decode leaves exit=1, complete=false, 1 failure, and keeps 5 finished rows",
        rc == 1 and m1.get("complete") is False and len(m1.get("failures", [])) == 1
        and len(m1.get("rows", [])) == 5,
        f"rc={rc} complete={m1.get('complete')} failures={m1.get('failures')} n_rows={len(m1.get('rows', []))}",
    )

    fx1_inc = make_fixture(d / "b1_incomplete", missing_rep_ckpt=True)
    rc_inc, out_inc = run_decode(ctx, fx1_inc, jobs=1)
    m1_inc = json.loads((fx1_inc["out"] / "outputs_manifest.json").read_text(encoding="utf-8"))
    ctx.check(
        "B1: missing checkpoint leaves exit=1, complete=false, and lists incomplete run",
        rc_inc == 1 and m1_inc.get("complete") is False and len(m1_inc.get("incomplete", [])) == 1,
        f"rc={rc_inc} complete={m1_inc.get('complete')} incomplete={m1_inc.get('incomplete')}",
    )

    # =========================================================================
    # B3: resume keeps every reused row and decodes only the missing one; duplicate keys refused
    # =========================================================================
    calls2 = d / "b1_fail/calls2.log"
    rc_res, out_res = run_decode(
        ctx, fx1,
        extra_env={"STUB_CALL_LOG": str(calls2)},
        jobs=2,
    )
    m_res = json.loads((fx1["out"] / "outputs_manifest.json").read_text(encoding="utf-8"))
    call_lines2 = read_lines(calls2) if calls2.is_file() else []
    ctx.check(
        "B3: resume decodes only the 1 missing job, keeps all 5 reused rows, and sets complete=true",
        rc_res == 0 and m_res.get("complete") is True and len(m_res.get("rows", [])) == 6
        and call_lines2 == ["ft_un_rep_lr1_s42_st2\tnewstest2014"],
        f"rc={rc_res} complete={m_res.get('complete')} calls={call_lines2} out={out_res[-300:]}",
    )

    # Out-of-order resume interruption: delete the first 2 .hyp files, fail on job 2 -> later 4 cached rows stay!
    (fx1["out"] / "baseline_v1.1_averaged.newstest2014.hyp").unlink()
    (fx1["out"] / "baseline_v1.1_averaged.heldout_un.hyp").unlink()
    calls3 = d / "b1_fail/calls3.log"
    inspect3 = d / "b1_fail/inspect3.jsonl"
    rc_ooo, _ = run_decode(
        ctx, fx1,
        extra_env={
            "STUB_FAIL_KEY": "baseline:heldout_un",
            "STUB_CALL_LOG": str(calls3),
            "STUB_INSPECT_MANIFEST": str(fx1["out"] / "outputs_manifest.json"),
            "STUB_INSPECT_OUT": str(inspect3),
        },
        jobs=1,
    )
    m_ooo = json.loads((fx1["out"] / "outputs_manifest.json").read_text(encoding="utf-8"))
    call_lines3 = read_lines(calls3) if calls3.is_file() else []
    insp3 = [json.loads(ln) for ln in read_lines(inspect3) if ln] if inspect3.is_file() else []
    ctx.check(
        "B3: interrupted out-of-order resume keeps all 4 later cached rows (never clobbered) and only decodes missing jobs",
        rc_ooo == 1 and m_ooo.get("complete") is False and len(m_ooo.get("rows", [])) == 5
        and len(call_lines3) == 2
        and len(insp3) >= 2 and insp3[-1]["n_rows"] == 5 and insp3[-1]["complete"] is False,
        f"rc={rc_ooo} rows={len(m_ooo.get('rows', []))} calls={call_lines3} insp3={insp3}",
    )

    # Duplicate (run, testset) keys refused before starting pool
    fx_dup = make_fixture(d / "b3_dup")
    dup_lines = read_lines(fx_dup["runner"])
    dup_lines.append(dup_lines[1])  # exact duplicate run_name
    write_lines(fx_dup["runner"], dup_lines)
    calls_dup = d / "b3_dup/calls_dup.log"
    rc_dup, out_dup = run_decode(ctx, fx_dup, extra_env={"STUB_CALL_LOG": str(calls_dup)}, jobs=2)
    ctx.check(
        "B3: duplicate (run, testset) keys are refused with exit 2 before decoding anything",
        rc_dup == 2 and "duplicate" in out_dup.lower() and not calls_dup.exists(),
        f"rc={rc_dup} out={out_dup[-300:]}",
    )

    # =========================================================================
    # B2: pinned FLORES+ devtest sha256/line count, .jsonl refused, --allow-unpinned-flores
    # =========================================================================
    fx_fl = make_fixture(d / "b2_flores")
    fl_dir = d / "b2_flores/flores"
    write_lines(fl_dir / "devtest.en", ["hello world", "good morning", "see you"])
    write_lines(fl_dir / "devtest.fr", ["bonjour monde", "bon matin", "a bientot"])
    write_lines(fl_dir / "eng_Latn.jsonl", [json.dumps({"id": i, "text": f"s{i}"}) for i in range(3)])
    write_lines(fl_dir / "fra_Latn.jsonl", [json.dumps({"id": i, "text": f"t{i}"}) for i in range(3)])

    rc_fl_bad, out_fl_bad = run_decode(
        ctx, fx_fl,
        extra_args=["--flores-src", str(fl_dir / "devtest.en"), "--flores-ref", str(fl_dir / "devtest.fr")],
    )
    ctx.check(
        "B2: unpinned FLORES+ devtest (wrong sha256 / line count) is refused with exit 2",
        rc_fl_bad == 2 and "sha256" in out_fl_bad,
        f"rc={rc_fl_bad} out={out_fl_bad[-300:]}",
    )

    rc_jl1, out_jl1 = run_decode(
        ctx, fx_fl,
        extra_args=["--flores-src", str(fl_dir / "eng_Latn.jsonl"), "--flores-ref", str(fl_dir / "fra_Latn.jsonl")],
    )
    ctx.check(
        "B2: .jsonl FLORES+ input is refused with exit 2",
        rc_jl1 == 2 and ".jsonl" in out_jl1,
        f"rc={rc_jl1} out={out_jl1[-300:]}",
    )

    rc_jl2, out_jl2 = run_decode(
        ctx, fx_fl,
        extra_args=[
            "--flores-src", str(fl_dir / "eng_Latn.jsonl"),
            "--flores-ref", str(fl_dir / "fra_Latn.jsonl"),
            "--allow-unpinned-flores",
        ],
    )
    ctx.check(
        "B2: .jsonl FLORES+ input is STILL refused even with --allow-unpinned-flores",
        rc_jl2 == 2 and ".jsonl" in out_jl2,
        f"rc={rc_jl2} out={out_jl2[-300:]}",
    )

    rc_fl_ok, out_fl_ok = run_decode(
        ctx, fx_fl,
        extra_args=[
            "--flores-src", str(fl_dir / "devtest.en"),
            "--flores-ref", str(fl_dir / "devtest.fr"),
            "--allow-unpinned-flores",
        ],
    )
    m_fl = json.loads((fx_fl["out"] / "outputs_manifest.json").read_text(encoding="utf-8")) if rc_fl_ok == 0 else {}
    ctx.check(
        "B2: --allow-unpinned-flores accepts plain text FLORES+ and records the flag in outputs_manifest.json",
        rc_fl_ok == 0 and m_fl.get("complete") is True and m_fl.get("allow_unpinned_flores") is True
        and "flores_devtest" in m_fl.get("testsets", {}) and len(m_fl.get("rows", [])) == 9,
        f"rc={rc_fl_ok} allow={m_fl.get('allow_unpinned_flores')} out={out_fl_ok[-300:]}",
    )

    # =========================================================================
    # B5: src/ref line-count mismatch -> exit 2; BLEU cross-check WARNING keeps exit 0
    # =========================================================================
    fx_mis = make_fixture(d / "b5_mismatch", bad_news_len=True)
    rc_m1, out_m1 = run_decode(ctx, fx_mis, extra_args=["--max-src-tokens", "254"])
    rc_m0, out_m0 = run_decode(ctx, fx_mis, extra_args=["--max-src-tokens", "0"])
    ctx.check(
        "B5: src/ref line-count mismatch exits 2 both with and without --max-src-tokens",
        rc_m1 == 2 and rc_m0 == 2,
        f"rc(254)={rc_m1} rc(0)={rc_m0} out1={out_m1[-200:]} out0={out_m0[-200:]}",
    )

    fx_cc = make_fixture(d / "b5_crosscheck")
    tsv_bad = d / "b5_crosscheck/probe_bad.tsv"
    write_lines(tsv_bad, [
        "condition\tseed\ttestset\tbleu",
        "baseline\t-\tnewstest2014\t35.00",
        "ft_un_div\t42\tnewstest2014\t33.50",
        "ft_un_rep\t42\tnewstest2014\t30.00",  # stub decodes 31.25 -> diff +1.25
    ])
    rc_cc, out_cc = run_decode(ctx, fx_cc, extra_args=["--probe-tsv", str(tsv_bad)])
    m_cc = json.loads((fx_cc["out"] / "outputs_manifest.json").read_text(encoding="utf-8")) if rc_cc == 0 else {}
    cc = m_cc.get("bleu_crosscheck") or {}
    ctx.check(
        "B5: BLEU cross-check mismatch prints WARNING listing the diff while keeping exit code 0",
        rc_cc == 0 and "WARNING" in out_cc and "ft_un_rep" in out_cc
        and cc.get("compared") == 3 and cc.get("exact") == 2
        and len(cc.get("mismatches", [])) == 1
        and abs(cc["mismatches"][0]["diff"] - 1.25) < 1e-6,
        f"rc={rc_cc} cc={cc} out={out_cc[-400:]}",
    )

    tsv_ok = d / "b5_crosscheck/probe_ok.tsv"
    write_lines(tsv_ok, [
        "condition\tseed\ttestset\tbleu",
        "baseline\t-\tnewstest2014\t35.00",
        "ft_un_div\t42\tnewstest2014\t33.50",
        "ft_un_rep\t42\tnewstest2014\t31.25",
    ])
    rc_cc2, out_cc2 = run_decode(ctx, fx_cc, extra_args=["--probe-tsv", str(tsv_ok)])
    ctx.check(
        "B5: exact BLEU cross-check prints no cross-check WARNING",
        rc_cc2 == 0 and "WARNING: BLEU cross-check" not in out_cc2,
        f"rc={rc_cc2} out={out_cc2[-300:]}",
    )

    # =========================================================================
    # B4: relative test-set paths copied into <out>/testsets/ (post-filter); survives move
    # =========================================================================
    fx4 = make_fixture(d / "b4_rel", lr="1", add_long_heldout=True)
    rc4, out4 = run_decode(ctx, fx4, extra_args=["--max-src-tokens", "10"], probe_name="e06", lr="1")
    m4 = json.loads((fx4["out"] / "outputs_manifest.json").read_text(encoding="utf-8")) if rc4 == 0 else {}
    ts4 = m4.get("testsets", {})
    rel_ok = (
        rc4 == 0
        and m4.get("complete") is True
        and (m4.get("test_rows_dropped") or {}).get("heldout_un") == 1
        and set(ts4.keys()) == {"newstest2014", "heldout_un"}
        and ts4["newstest2014"]["src"] == "testsets/newstest2014.en"
        and ts4["newstest2014"]["ref"] == "testsets/newstest2014.fr"
        and ts4["newstest2014"]["lines"] == 3
        and ts4["heldout_un"]["src"] == "testsets/heldout_un.en"
        and ts4["heldout_un"]["ref"] == "testsets/heldout_un.fr"
        and ts4["heldout_un"]["lines"] == 2
        and sha256_file(fx4["out"] / "testsets/newstest2014.en") == ts4["newstest2014"]["src_sha256"]
        and sha256_file(fx4["out"] / "testsets/heldout_un.fr") == ts4["heldout_un"]["ref_sha256"]
        and len(read_lines(fx4["out"] / "testsets/heldout_un.en")) == 2
    )
    ctx.check(
        "B4: post-filter test sets copied into <out>/testsets/<ts>.{en,fr} and recorded as relative paths with sha256/lines",
        rel_ok,
        f"rc={rc4} ts4={ts4} dropped={m4.get('test_rows_dropped')} out={out4[-300:]}",
    )

    # Move outputs dir AND delete original test sets + filtered_tests so only relative paths inside moved dir exist
    moved_out = d / "b4_moved/e06_outputs_relocated"
    moved_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(fx4["out"]), str(moved_out))
    shutil.rmtree(fx4["mt"] / "data_enfr_v1")
    (fx4["ctrl"] / "heldout_un.en").unlink()
    (fx4["ctrl"] / "heldout_un.fr").unlink()
    if (moved_out / "filtered_tests").exists():
        shutil.rmtree(moved_out / "filtered_tests")

    # Direct resolver check (works even without sacrebleu or GPU)
    sec_mod = load_module("e06_secondary_t", ctx.ROOT / "phase0/e06_secondary.py")
    neu_mod = load_module("e06_neural_t", ctx.ROOT / "phase0/e06_neural_metrics.py")
    p_sec_src = sec_mod.resolve_testset_file(moved_out, "testsets/newstest2014.en", "newstest2014", "en")
    p_neu_ref = neu_mod.resolve_testset_file(moved_out, "testsets/heldout_un.fr", "heldout_un", "fr")
    ctx.check(
        "B4: e06_secondary and e06_neural_metrics resolve relative paths inside moved outputs dir",
        p_sec_src == (moved_out / "testsets/newstest2014.en").resolve()
        and p_neu_ref == (moved_out / "testsets/heldout_un.fr").resolve()
        and sha256_file(p_sec_src) == ts4["newstest2014"]["src_sha256"],
        f"sec={p_sec_src} neu={p_neu_ref}",
    )

    # Also build an E0.6-LR moved outputs dir for B6
    fx_lr = make_fixture(d / "b6_lr", lr="0.15")
    rc_lr, out_lr = run_decode(ctx, fx_lr, probe_name="e06lr015", lr="0.15")
    moved_lr = d / "b6_lr_moved/e06lr015_outputs"
    moved_lr.parent.mkdir(parents=True, exist_ok=True)
    if rc_lr == 0:
        shutil.move(str(fx_lr["out"]), str(moved_lr))

    # =========================================================================
    # e06_secondary.py end-to-end (B4 moved dir, B6 metadata, B7 chrF/chrF++/FGU)
    # =========================================================================
    rc_sb, _ = ctx.run(["-c", "import sacrebleu"])
    have_sacrebleu = (rc_sb == 0)
    fgu_script = ctx.ROOT / "phase0/next/cpu_items/item6_forgetting/forgetgenuse.py"
    if not have_sacrebleu:
        ctx.skip("e06_secondary.py on fake outputs (B4/B6/B7)", "sacrebleu is not importable")
    elif not fgu_script.is_file():
        ctx.skip("e06_secondary.py on fake outputs (B4/B6/B7)", f"missing {fgu_script}")
    else:
        sec_out = d / "sec/e06_secondary.json"
        p_sec = subprocess.run(
            [
                ctx.PY, str(ctx.ROOT / "phase0/e06_secondary.py"),
                "--outputs-dir", str(moved_out),
                "--data-dir", str(fx4["ctrl"]),
                "--out", str(sec_out),
            ],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        sec_txt = p_sec.stdout + p_sec.stderr
        sec_doc = json.loads(sec_out.read_text(encoding="utf-8")) if (p_sec.returncode == 0 and sec_out.is_file()) else {}

        # Independent chrF / chrF++ recomputation via ctx.PY (no top-level sacrebleu import here)
        ref_news_p = moved_out / "testsets/newstest2014.fr"
        hyp_rep_p = moved_out / "ft_un_rep_lr1_s42_st2.newstest2014.hyp"
        p_ind = subprocess.run(
            [
                ctx.PY, "-c",
                "import json, sys; from sacrebleu.metrics import CHRF; "
                "r=[ln[:-1] if ln.endswith('\\n') else ln for ln in open(sys.argv[1], encoding='utf-8', newline='\\n')]; "
                "h=[ln[:-1] if ln.endswith('\\n') else ln for ln in open(sys.argv[2], encoding='utf-8', newline='\\n')]; "
                "m0=CHRF(char_order=6, word_order=0, beta=2); m2=CHRF(char_order=6, word_order=2, beta=2); "
                "print(json.dumps({'chrf': float(m0.corpus_score(h, [r]).score), "
                "'chrfpp': float(m2.corpus_score(h, [r]).score)}))",
                str(ref_news_p), str(hyp_rep_p),
            ],
            capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
        rc_ind = p_ind.returncode
        ind = json.loads(p_ind.stdout.strip().split("\n")[-1]) if rc_ind == 0 and p_ind.stdout.strip() else {}

        rep_seed = (
            sec_doc.get("testsets", {}).get("newstest2014", {}).get("sets", {})
            .get("ft_un_rep", {}).get("seeds", [{}])[0]
        )
        fgu = rep_seed.get("forgetgenuse") or {}
        # Hand-computed exact ForgetGenUse for ft_un_rep on NEWS_FR:
        #   ID vocab = {le, chat, dort} -> ID ref_occ=4, B=4, lost=1 (chat) -> Eq1=1/4, per_base=1/4, macro=1/3
        #   OOD -> ref_occ=11, B=10 (parc missed by base), lost=2 (oiseau, bleu) -> Eq1=2/11, per_base=2/10
        #   All -> ref_occ=15, B=14, lost=3 -> Eq1=3/15, per_base=3/14
        fgu_ok = (
            fgu.get("All") is not None and abs(fgu["All"] - 3 / 15) < 1e-9
            and fgu.get("ID") is not None and abs(fgu["ID"] - 1 / 4) < 1e-9
            and fgu.get("OOD") is not None and abs(fgu["OOD"] - 2 / 11) < 1e-9
            and fgu.get("All_per_base_correct") is not None and abs(fgu["All_per_base_correct"] - 3 / 14) < 1e-9
            and fgu.get("ID_macro") is not None and abs(fgu["ID_macro"] - 1 / 3) < 1e-9
            and fgu.get("OOD_per_base_correct") is not None and abs(fgu["OOD_per_base_correct"] - 2 / 10) < 1e-9
        )
        sigs = sec_doc.get("signatures") or {}
        chrf_ok = (
            rc_ind == 0
            and rep_seed.get("chrf") is not None and abs(rep_seed["chrf"] - ind["chrf"]) < 1e-9
            and rep_seed.get("chrfpp") is not None and abs(rep_seed["chrfpp"] - ind["chrfpp"]) < 1e-9
            and sec_doc.get("chrf_settings") == {"char_order": 6, "beta": 2, "chrf_word_order": 0, "chrfpp_word_order": 2}
            and isinstance(sigs.get("chrf"), str) and sigs["chrf"] in sec_txt
            and isinstance(sigs.get("chrfpp"), str) and sigs["chrfpp"] in sec_txt
        )
        ctx.check(
            "B4/B6/B7: e06_secondary.py scores moved outputs dir, records E0.6/probe/lr_scale, exact chrF/chrF++/signatures, and ForgetGenUse Eq 1 + variants",
            p_sec.returncode == 0
            and sec_doc.get("experiment") == "E0.6"
            and sec_doc.get("probe") == "e06"
            and sec_doc.get("lr_scale") == "1"
            and sec_doc.get("deciding") is False
            and set(sec_doc.get("testsets", {}).keys()) == {"newstest2014", "heldout_un"}
            and "E0.6 SECONDARY METRICS" in sec_txt
            and "e06 / 1" in sec_txt
            and "ForgetGenUse variants" in sec_txt
            and "NOT the registered measure" in sec_txt
            and chrf_ok and fgu_ok,
            f"rc={p_sec.returncode} fgu={fgu} chrf_ok={chrf_ok} out={sec_txt[-600:]}",
        )

        # B6: E0.6-LR labelling
        sec_lr_out = d / "sec/e06lr015_secondary.json"
        p_seclr = subprocess.run(
            [
                ctx.PY, str(ctx.ROOT / "phase0/e06_secondary.py"),
                "--outputs-dir", str(moved_lr),
                "--data-dir", str(fx_lr["ctrl"]),
                "--out", str(sec_lr_out),
            ],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        seclr_txt = p_seclr.stdout + p_seclr.stderr
        seclr_doc = json.loads(sec_lr_out.read_text(encoding="utf-8")) if (p_seclr.returncode == 0 and sec_lr_out.is_file()) else {}
        ctx.check(
            "B6: e06_secondary.py labels probe=e06lr015 as E0.6-LR with probe and lr_scale in JSON and header",
            p_seclr.returncode == 0
            and seclr_doc.get("experiment") == "E0.6-LR"
            and seclr_doc.get("probe") == "e06lr015"
            and seclr_doc.get("lr_scale") == "0.15"
            and "E0.6-LR SECONDARY METRICS" in seclr_txt
            and "e06lr015 / 0.15" in seclr_txt,
            f"rc={p_seclr.returncode} out={seclr_txt[-400:]}",
        )

        # B4: sha256 tamper check on moved outputs dir
        tampered = d / "sec/tampered_outputs"
        shutil.copytree(moved_out, tampered)
        with open(tampered / "testsets/newstest2014.en", "a", encoding="utf-8", newline="\n") as f:
            f.write("extra\n")
        p_tamp = subprocess.run(
            [
                ctx.PY, str(ctx.ROOT / "phase0/e06_secondary.py"),
                "--outputs-dir", str(tampered),
                "--data-dir", str(fx4["ctrl"]),
                "--out", str(d / "sec/tampered.json"),
            ],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        ctx.check(
            "B4: e06_secondary.py refuses a tampered test-set file (sha256 mismatch)",
            p_tamp.returncode != 0 and "sha256" in (p_tamp.stdout + p_tamp.stderr),
            f"rc={p_tamp.returncode} out={(p_tamp.stdout + p_tamp.stderr)[-300:]}",
        )

    # =========================================================================
    # B8 & B9: offline stub checks for e06_neural_metrics.py and e06_metrics_run.sh
    # =========================================================================
    nshim = d / "neural_shim"
    (nshim / "metricx24").mkdir(parents=True, exist_ok=True)
    (nshim / "torch.py").write_text(
        "__version__ = '0.0-stub'\n"
        "class _Cuda:\n"
        "    @staticmethod\n"
        "    def is_available():\n"
        "        return False\n"
        "    @staticmethod\n"
        "    def empty_cache():\n"
        "        pass\n"
        "cuda = _Cuda\n",
        encoding="utf-8",
    )
    (nshim / "comet.py").write_text(
        "import os\n"
        "__version__ = '0.0-stub'\n"
        "def download_model(mid):\n"
        "    raise RuntimeError('download_model must not be called for local ckpt')\n"
        "class _Pred:\n"
        "    def __init__(self, scores, system_score):\n"
        "        self.scores = scores\n"
        "        self.system_score = system_score\n"
        "class _Model:\n"
        "    def predict(self, data, batch_size=64, gpus=0):\n"
        "        mode = os.environ.get('STUB_COMET_MODE', 'ok')\n"
        "        if mode == 'nan':\n"
        "            return _Pred([float('nan')] * len(data), float('nan'))\n"
        "        if mode == 'badlen':\n"
        "            return _Pred([0.8] * max(0, len(data) - 1), 0.8)\n"
        "        return _Pred([0.8125] * len(data), 0.8125)\n"
        "def load_from_checkpoint(p):\n"
        "    return _Model()\n",
        encoding="utf-8",
    )
    (nshim / "metricx24/__init__.py").write_text("", encoding="utf-8")
    (nshim / "metricx24/predict.py").write_text(
        "import argparse, json, os\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--input_file', required=True)\n"
        "ap.add_argument('--output_file', required=True)\n"
        "args, _ = ap.parse_known_args()\n"
        "logp = os.environ.get('STUB_MX_LOG')\n"
        "if logp:\n"
        "    with open(logp, 'a', encoding='utf-8', newline='\\n') as f:\n"
        "        f.write(json.dumps({'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}) + '\\n')\n"
        "with open(args.input_file, encoding='utf-8', newline='\\n') as f:\n"
        "    rows = [ln[:-1] if ln.endswith('\\n') else ln for ln in f if ln.strip()]\n"
        "print(f'stub metricx scored {len(rows)} segments')\n"
        "with open(args.output_file, 'w', encoding='utf-8', newline='\\n') as f:\n"
        "    for _ in rows:\n"
        "        f.write(json.dumps({'prediction': 2.5}) + '\\n')\n",
        encoding="utf-8",
    )
    local_ckpt = d / "neural_shim/local_comet.ckpt"
    local_ckpt.write_text("stub-ckpt\n", encoding="utf-8")
    mx_log = d / "neural_shim/mx_calls.jsonl"
    neural_out = d / "neural_out/e06lr015_neural_newstest2014.json"
    n_env_base = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(nshim), os.environ.get("PYTHONPATH")])),
        "CUDA_VISIBLE_DEVICES": "9",
        "STUB_MX_LOG": str(mx_log),
    }

    def run_neural(extra_args: list[str], extra_env: dict[str, str] | None = None) -> tuple[int, str]:
        env = {**n_env_base, **(extra_env or {})}
        p = subprocess.run(
            [ctx.PY, str(ctx.ROOT / "phase0/e06_neural_metrics.py"), *extra_args],
            capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
        )
        return p.returncode, p.stdout + p.stderr

    rc_g, out_g = run_neural([
        "--outputs-dir", str(moved_lr), "--out", str(neural_out), "--gpu", "0,1", "--allow-cpu",
    ])
    ctx.check("B8(e): --gpu containing a comma is refused", rc_g != 0 and "--gpu" in out_g, out_g[-200:])

    # B8(b) bad COMET outputs refused
    rc_nan, out_nan = run_neural(
        ["--outputs-dir", str(moved_lr), "--out", str(neural_out), "--testsets", "newstest2014",
         "--comet-model", str(local_ckpt), "--skip-metricx", "--allow-cpu"],
        {"STUB_COMET_MODE": "nan"},
    )
    rc_blen, out_blen = run_neural(
        ["--outputs-dir", str(moved_lr), "--out", str(neural_out), "--testsets", "newstest2014",
         "--comet-model", str(local_ckpt), "--skip-metricx", "--allow-cpu"],
        {"STUB_COMET_MODE": "badlen"},
    )
    ctx.check(
        "B8(b): COMET refuses non-finite scores and mismatched segment-score counts",
        rc_nan != 0 and "non-finite" in out_nan and rc_blen != 0 and "segment scores" in out_blen,
        f"nan=({rc_nan}) blen=({rc_blen})",
    )

    # B8(f) merge across --skip-metricx then --skip-comet + B8(c) log file & reuse + B8(e) CUDA_VISIBLE_DEVICES=""
    rc_c1, out_c1 = run_neural([
        "--outputs-dir", str(moved_lr), "--out", str(neural_out), "--testsets", "newstest2014",
        "--comet-model", str(local_ckpt), "--skip-metricx", "--allow-cpu",
    ])
    rc_m2, out_m2 = run_neural([
        "--outputs-dir", str(moved_lr), "--out", str(neural_out), "--testsets", "newstest2014",
        "--metricx-python", ctx.PY, "--skip-comet", "--allow-cpu",
    ])
    # Second MetricX run should reuse out_jsonl without calling stub predict.py again
    rc_m3, out_m3 = run_neural([
        "--outputs-dir", str(moved_lr), "--out", str(neural_out), "--testsets", "newstest2014",
        "--metricx-python", ctx.PY, "--skip-comet", "--allow-cpu",
    ])
    ndoc = json.loads(neural_out.read_text(encoding="utf-8")) if neural_out.is_file() else {}
    mx_calls = [json.loads(ln) for ln in read_lines(mx_log) if ln] if mx_log.is_file() else []
    work_log = neural_out.parent / f"{neural_out.stem}_metricx_work/metricx_newstest2014.log"
    base_seed = (
        ndoc.get("testsets", {}).get("newstest2014", {}).get("sets", {})
        .get("baseline", {}).get("seeds", [{}])[0]
    )
    ctx.check(
        "B6/B8: local COMET ckpt, --allow-cpu masks CUDA, MetricX logs & reuses JSONL, --out merges skipped metric, no 'untested'",
        rc_c1 == 0 and rc_m2 == 0 and rc_m3 == 0
        and ndoc.get("experiment") == "E0.6-LR"
        and ndoc.get("probe") == "e06lr015"
        and ndoc.get("lr_scale") == "0.15"
        and "untested" not in ndoc
        and isinstance(ndoc.get("comet22"), dict) and isinstance(ndoc.get("metricx24"), dict)
        and base_seed.get("comet22") == 0.8125 and base_seed.get("metricx24") == 2.5
        and len(mx_calls) == 1 and mx_calls[0].get("cuda") == ""
        and work_log.is_file() and "stub metricx scored" in work_log.read_text(encoding="utf-8"),
        f"rcs=({rc_c1},{rc_m2},{rc_m3}) mx_calls={mx_calls} base_seed={base_seed}",
    )

    # B8(f) refuse overwrite for a different manifest unless --overwrite
    rc_ow_ref, out_ow_ref = run_neural([
        "--outputs-dir", str(moved_out), "--out", str(neural_out), "--testsets", "newstest2014",
        "--comet-model", str(local_ckpt), "--skip-metricx", "--allow-cpu",
    ])
    rc_ow_ok, out_ow_ok = run_neural([
        "--outputs-dir", str(moved_out), "--out", str(neural_out), "--testsets", "newstest2014",
        "--comet-model", str(local_ckpt), "--skip-metricx", "--allow-cpu", "--overwrite",
    ])
    ndoc2 = json.loads(neural_out.read_text(encoding="utf-8")) if neural_out.is_file() else {}
    ctx.check(
        "B8(f): refuses overwriting --out for a different manifest without --overwrite, and allows with --overwrite",
        rc_ow_ref != 0 and "--overwrite" in out_ow_ref
        and rc_ow_ok == 0 and ndoc2.get("probe") == "e06" and ndoc2.get("metricx24") is None,
        f"ref=({rc_ow_ref}) ok=({rc_ow_ok}) probe={ndoc2.get('probe')}",
    )

    # B9: e06_metrics_run.sh refuses unset or non-executable METRICX_PY
    m_sft = d / "b9_sft"
    m_sft.mkdir(parents=True, exist_ok=True)
    non_exec = d / "b9_sft/not_exec.py"
    non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
    non_exec.chmod(0o644)
    sh_env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(d), "SFT": str(m_sft), "PY": ctx.PY}
    p_unset = subprocess.run(
        ["bash", str(ctx.ROOT / "phase0/e06_metrics_run.sh")],
        capture_output=True, text=True, encoding="utf-8", timeout=60, env=sh_env,
    )
    p_noex = subprocess.run(
        ["bash", str(ctx.ROOT / "phase0/e06_metrics_run.sh")],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
        env={**sh_env, "METRICX_PY": str(non_exec)},
    )
    ctx.check(
        "B9: e06_metrics_run.sh refuses unset or non-executable METRICX_PY",
        p_unset.returncode != 0 and "METRICX_PY" in (p_unset.stdout + p_unset.stderr)
        and p_noex.returncode != 0 and "METRICX_PY" in (p_noex.stdout + p_noex.stderr),
        f"unset={p_unset.returncode} noex={p_noex.returncode}",
    )
