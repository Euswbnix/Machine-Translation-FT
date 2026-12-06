#!/usr/bin/env python3
"""Decode finished E0.6 / E0.6-LR checkpoints and keep every hypothesis with its sha256.

e03_collect.py (kept unmodified) runs Machine_translation/scripts/eval_bleu.py without --out
and evaluates only newstest2014 and manifest.json's heldout_sets. E0.6 (Decision 11)
requires every system's decoded outputs for newstest2014, heldout_un, and (when its files are
present locally) FLORES+ devtest, written one hypothesis per source line with their sha256, so
CPU secondary metrics (chrF, chrF++, ForgetGenUse) and GPU neural metrics (COMET-22,
MetricX-24) can score the exact same kept outputs without re-decoding.

Reuses:
  - Machine_translation/scripts/eval_bleu.py --beam 5 --length-penalty 1.0 --out <hyp>,
    matching e05_redecode.py and e03_collect.py;
  - run_stage2.sh parsing, SentencePiece max-src-tokens filtering, stale-controls / marker
    checks, and multi-GPU worker leasing from e03_collect.py;
  - output naming (<run>.<testset>.hyp, baseline_v1.1_averaged.<testset>.hyp) and line-count
    / sha256 verification from e05_redecode.py.

Resumable: existing outputs whose sha256 and provenance (checkpoint, config, test files,
eval script, beam, length penalty) match outputs_manifest.json are skipped. Every finished
decode is published atomically (.tmp -> os.replace) and recorded immediately in
outputs_manifest.json and outputs.sha256.

Exit codes:
  0  all runs + baseline decoded on every test set
  1  one or more runs incomplete or decodes failed (finished outputs are still kept)
  2  stale controls/runs or invalid inputs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from controls_fingerprint import MARKER, fingerprint  # type: ignore
except ImportError:
    MARKER = "controls_sha"

    def fingerprint(data_dir: Path) -> dict:
        d = Path(data_dir)
        mp = d / "manifest.json"
        if not mp.is_file():
            sys.exit(f"cannot fingerprint {d}: missing manifest.json")
        man = json.loads(mp.read_text(encoding="utf-8"))
        names = sorted(set(man.get("written", [])) | {"manifest.json"})
        files = {n: sha256_file(d / n) for n in names}
        blob = "".join(f"{n}\t{files[n]}\n" for n in names)
        return {"controls_sha": hashlib.sha256(blob.encode("utf-8")).hexdigest(), "files": files}

BLEU_RE = re.compile(r"BLEU \([a-z]+, sacrebleu 13a\): ([0-9.]+)")
RUN_RE = re.compile(r"python\s+train\.py\s.*?--config\s+(\S+).*?--seed\s+(\d+).*?--suffix\s+(\S+)")
COND_RE = re.compile(r"([A-Za-z0-9_]+)_lr")
BUDGET_KEYS = ("global_step", "applied_target_tokens", "optimizer_steps", "dropped_tokens", "total_train_tokens")
BASELINE_RUN = "baseline_v1.1_averaged"
FLORES_DEVTEST_SRC_SHA256 = "612e9fbe87997617c0fa8fa8929654a4f49b728d96738112c2b86ef6a1d78d88"
FLORES_DEVTEST_REF_SHA256 = "7705fd9e7384d9d08bca868845c092d94b11b9fbead4531809df9e669670d7a5"
FLORES_DEVTEST_LINES = 1012

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path: Path) -> list[str]:
    """Read lines split strictly on '\\n' (never splitlines(), which splits on U+2028/CR)."""
    with open(path, encoding="utf-8", newline="\n") as f:
        return [ln[:-1] if ln.endswith("\n") else ln for ln in f]


def load_cfg(path: Path) -> dict:
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def parse_runner(runner: Path, lr: str) -> list[dict]:
    runs = []
    for line in runner.read_text(encoding="utf-8").split("\n"):
        m = RUN_RE.search(line)
        if not m:
            continue
        cfg = m.group(1).replace("${LR}", lr)
        cm = COND_RE.match(Path(cfg).name)
        if not cm:
            sys.exit(f"cannot derive a condition from config name {cfg!r}")
        runs.append({
            "condition": cm.group(1),
            "seed": int(m.group(2)),
            "suffix": m.group(3),
            "config": Path(cfg),
        })
    if not runs:
        sys.exit(f"no train.py lines parsed from {runner}")
    return runs


def held_out_sets(ctrl: Path) -> list[str]:
    mp = ctrl / "manifest.json"
    if not mp.is_file():
        return ["heldout_un"]
    try:
        man = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"cannot read {mp}: {exc}")
    if "heldout_sets" not in man:
        return ["heldout_un"]
    names = list(man["heldout_sets"])
    bad = [x for x in names if not re.fullmatch(r"heldout_[A-Za-z0-9_.\-]+", x)]
    if bad:
        sys.exit(f"{mp} lists malformed held-out set names: {bad}")
    return names


def _spm_encoder(cfg: dict, mt: Path):
    spm_path = (cfg.get("data") or {}).get("spm_model") or (cfg.get("data") or {}).get("spm")
    if not spm_path:
        return None
    sp_file = Path(spm_path)
    if not sp_file.is_absolute():
        sp_file = mt / sp_file
    if not sp_file.is_file():
        return None
    try:
        import sentencepiece as spm_mod
    except ImportError:
        return None
    return spm_mod.SentencePieceProcessor(model_file=str(sp_file)).encode


def filter_long_rows(tests: dict[str, tuple[Path, Path]], limit: int, cfg: dict, mt: Path, work: Path):
    """Mirror e03_collect.py's max-src-tokens filtering so decoded files match collected BLEU."""
    how = "sentencepiece"
    encode = _spm_encoder(cfg, mt)
    if encode is None:
        how = "whitespace words (a lower bound on subword tokens)"
        encode = str.split
        print(f"  WARNING (decode test set): no SentencePiece tokenizer available; measuring row "
              f"lengths in {how}.")
    work.mkdir(parents=True, exist_ok=True)
    out_tests: dict[str, tuple[Path, Path]] = {}
    dropped: dict[str, int] = {}
    for name, (src, ref) in tests.items():
        s_lines = read_lines(src)
        r_lines = read_lines(ref)
        if len(s_lines) != len(r_lines):
            print(f"REFUSED: {name}: {len(s_lines)} source rows but {len(r_lines)} reference rows",
                  file=sys.stderr)
            raise SystemExit(2)
        keep = [i for i, (x, y) in enumerate(zip(s_lines, r_lines))
                if len(encode(x)) <= limit and len(encode(y)) <= limit]
        dropped[name] = len(s_lines) - len(keep)
        if not keep:
            print(f"REFUSED: {name}: every row exceeds {limit} tokens; nothing to decode",
                  file=sys.stderr)
            raise SystemExit(2)
        if dropped[name] == 0:
            out_tests[name] = (src, ref)
            continue
        fs, fr = work / f"{name}.en", work / f"{name}.fr"
        tmp_s, tmp_r = work / f"{name}.en.tmp", work / f"{name}.fr.tmp"
        with open(tmp_s, "w", encoding="utf-8", newline="\n") as a_, \
             open(tmp_r, "w", encoding="utf-8", newline="\n") as b_:
            for i in keep:
                a_.write(s_lines[i] + "\n")
                b_.write(r_lines[i] + "\n")
        os.replace(tmp_s, fs)
        os.replace(tmp_r, fr)
        out_tests[name] = (fs, fr)
        print(f"  WARNING (decode test set): {name}: dropped {dropped[name]} of {len(s_lines)} rows "
              f"longer than {limit} tokens; decoding {len(keep)} rows for every system")
    return out_tests, dropped, how


def ckpt_info(ckpt: Path):
    if not HAVE_TORCH:
        return None
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    return {k: d.get(k) for k in BUDGET_KEYS}


def read_probe_tsv(path: Path) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for ln in path.read_text(encoding="utf-8").split("\n"):
        parts = ln.split()
        if not parts or parts[0] == "condition" or len(parts) < 4:
            continue
        try:
            out[(parts[0], parts[1], parts[2])] = float(parts[3])
        except ValueError:
            continue
    return out


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        for chunk in iter(lambda: fin.read(1 << 20), b""):
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(tmp, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mt-root", required=True)
    ap.add_argument("--runner", required=True)
    ap.add_argument("--lr-scale", required=True)
    ap.add_argument("--baseline-ckpt", required=True)
    ap.add_argument("--baseline-config", required=True)
    ap.add_argument("--controls-dir", required=True)
    ap.add_argument("--news-src", default="data_enfr_v1/test.en")
    ap.add_argument("--news-ref", default="data_enfr_v1/test.fr")
    ap.add_argument("--flores-src", default=None,
                    help="optional local FLORES+ devtest English source (no credentials handled)")
    ap.add_argument("--flores-ref", default=None,
                    help="optional local FLORES+ devtest French reference")
    ap.add_argument("--allow-unpinned-flores", action="store_true",
                    help="lift FLORES+ devtest sha256 and 1,012-line checks (tests only; .jsonl is still refused)")
    ap.add_argument("--out", required=True, help="output directory for .hyp files and manifests")
    ap.add_argument("--filtered-dir", default=None,
                    help="directory for length-filtered test copies (default: <out>/filtered_tests)")
    ap.add_argument("--probe-tsv", default=None,
                    help="optional e06_probe.tsv to cross-check BLEU for newstest2014 and heldout_un")
    ap.add_argument("--probe-name", default="e06", help="recorded in outputs_manifest.json")
    ap.add_argument("--jobs", type=int, default=1, help="parallel decodes, one GPU each")
    ap.add_argument("--eval-script", default="scripts/eval_bleu.py",
                    help="relative to --mt-root")
    ap.add_argument("--beam", default="5")
    ap.add_argument("--length-penalty", default="1.0")
    ap.add_argument("--max-src-tokens", type=int, default=254)
    a = ap.parse_args(argv)

    if bool(a.flores_src) != bool(a.flores_ref):
        print("REFUSED: --flores-src and --flores-ref must be given together", file=sys.stderr)
        return 2

    mt = Path(a.mt_root).expanduser().resolve()
    ctrl = Path(a.controls_dir).expanduser().resolve()
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    runner = Path(a.runner).expanduser()
    base_cfg = Path(a.baseline_config).expanduser().resolve()
    base_ckpt = Path(a.baseline_ckpt).expanduser()
    if not base_ckpt.is_absolute():
        base_ckpt = (mt / base_ckpt).resolve()
    else:
        base_ckpt = base_ckpt.resolve()

    if not base_ckpt.is_file():
        print(f"REFUSED: baseline checkpoint missing: {base_ckpt}", file=sys.stderr)
        return 2
    eval_script = mt / a.eval_script
    if not eval_script.is_file():
        print(f"REFUSED: eval script missing: {eval_script}", file=sys.stderr)
        return 2
    eval_sha = sha256_file(eval_script)

    news_src = Path(a.news_src) if Path(a.news_src).is_absolute() else mt / a.news_src
    news_ref = Path(a.news_ref) if Path(a.news_ref).is_absolute() else mt / a.news_ref
    tests: dict[str, tuple[Path, Path]] = {"newstest2014": (news_src.resolve(), news_ref.resolve())}
    for name in held_out_sets(ctrl):
        tests[name] = ((ctrl / f"{name}.en").resolve(), (ctrl / f"{name}.fr").resolve())
    if a.flores_src and a.flores_ref:
        fsrc_raw = Path(a.flores_src).expanduser()
        fref_raw = Path(a.flores_ref).expanduser()
        fsrc, fref = fsrc_raw.resolve(), fref_raw.resolve()
        for label, raw_p, res_p in (("--flores-src", fsrc_raw, fsrc), ("--flores-ref", fref_raw, fref)):
            if raw_p.name.lower().endswith(".jsonl") or res_p.name.lower().endswith(".jsonl"):
                print(f"REFUSED: {label} ({raw_p}) ends in .jsonl; extract plain text with "
                      f"phase0/e06_flores_text.py first", file=sys.stderr)
                return 2
        tests["flores_devtest"] = (fsrc, fref)
    missing_sets = [f"{k}: {p}" for k, (s, r) in tests.items() for p in (s, r) if not p.is_file()]
    if missing_sets:
        print("REFUSED: test sets missing:\n  " + "\n  ".join(missing_sets), file=sys.stderr)
        return 2

    if "flores_devtest" in tests and not a.allow_unpinned_flores:
        fsrc, fref = tests["flores_devtest"]
        flores_errs = []
        got_s_sha, got_r_sha = sha256_file(fsrc), sha256_file(fref)
        if got_s_sha != FLORES_DEVTEST_SRC_SHA256:
            flores_errs.append(f"--flores-src ({fsrc}) sha256 {got_s_sha} != pinned {FLORES_DEVTEST_SRC_SHA256}")
        if got_r_sha != FLORES_DEVTEST_REF_SHA256:
            flores_errs.append(f"--flores-ref ({fref}) sha256 {got_r_sha} != pinned {FLORES_DEVTEST_REF_SHA256}")
        n_fs, n_fr = len(read_lines(fsrc)), len(read_lines(fref))
        if n_fs != FLORES_DEVTEST_LINES or n_fr != FLORES_DEVTEST_LINES:
            flores_errs.append(f"line count ({n_fs} src, {n_fr} ref) != pinned {FLORES_DEVTEST_LINES}")
        if flores_errs:
            print("REFUSED: FLORES+ devtest failed pinned check:\n  " + "\n  ".join(flores_errs),
                  file=sys.stderr)
            return 2

    dropped_rows: dict[str, int] = {}
    length_measure = None
    filtered_dir = Path(a.filtered_dir).expanduser().resolve() if a.filtered_dir else (out / "filtered_tests")
    if a.max_src_tokens:
        tests, dropped_rows, length_measure = filter_long_rows(
            tests, a.max_src_tokens, load_cfg(base_cfg), mt, filtered_dir
        )

    for ts, (s, r) in tests.items():
        n_s, n_r = len(read_lines(s)), len(read_lines(r))
        if n_s != n_r:
            print(f"REFUSED: {ts}: {n_s} source lines vs {n_r} reference lines", file=sys.stderr)
            return 2

    want_sha = None
    mp = runner.parent / "matrix.json"
    if mp.is_file():
        want_sha = json.loads(mp.read_text(encoding="utf-8")).get("controls_sha")
    if want_sha:
        have = fingerprint(ctrl)["controls_sha"]
        if have != want_sha:
            print(f"STALE: {ctrl} fingerprints to {have[:12]}... != matrix {want_sha[:12]}...",
                  file=sys.stderr)
            return 2

    runs = parse_runner(runner, a.lr_scale)
    jobs = []
    incomplete: list[str] = []
    stale: list[str] = []

    for ts in tests:
        jobs.append((BASELINE_RUN, "baseline", "-", ts, base_ckpt, base_cfg))

    for r in runs:
        cfg_path = r["config"] if r["config"].is_absolute() else (mt / r["config"])
        cfg_path = cfg_path.resolve()
        cfg = load_cfg(cfg_path)
        ckdir = (mt / (cfg["checkpoint"]["dir"] + r["suffix"])).resolve()
        final = ckdir / "final.pt"
        label = f"{r['condition']} seed {r['seed']}"
        if want_sha:
            mk = ckdir / MARKER
            got = mk.read_text(encoding="utf-8").strip() if mk.is_file() else None
            if final.is_file() and got != want_sha:
                stale.append(f"{label}: marker {got!r} != {want_sha[:12]}...")
                continue
        if not final.is_file():
            incomplete.append(f"{label}: missing {final}")
            continue
        info = ckpt_info(final)
        tr = cfg.get("training") or {}
        if info is not None:
            if tr.get("max_target_tokens"):
                if (info.get("applied_target_tokens") or 0) < int(tr["max_target_tokens"]):
                    incomplete.append(f"{label}: applied {info.get('applied_target_tokens')} "
                                      f"< max_target_tokens {tr['max_target_tokens']}")
                    continue
            elif tr.get("max_steps") is not None and info.get("global_step") is not None:
                if info["global_step"] < tr["max_steps"]:
                    incomplete.append(f"{label}: stopped at step {info['global_step']} < {tr['max_steps']}")
                    continue
        run_name = ckdir.name
        for ts in tests:
            jobs.append((run_name, r["condition"], str(r["seed"]), ts, final, cfg_path))

    if stale:
        print("STALE RUNS:\n  " + "\n  ".join(stale), file=sys.stderr)
        return 2

    seen_keys: set[tuple[str, str]] = set()
    dup_keys: list[str] = []
    for j in jobs:
        k = (j[0], j[3])
        if k in seen_keys:
            dup_keys.append(f"{k[0]}.{k[1]}")
        seen_keys.add(k)
    if dup_keys:
        print("REFUSED: duplicate (run, testset) decode keys: " + ", ".join(sorted(set(dup_keys))),
              file=sys.stderr)
        return 2

    testsets_dir = out / "testsets"
    testsets_dir.mkdir(parents=True, exist_ok=True)
    test_meta: dict[str, dict] = {}
    test_abs: dict[str, tuple[Path, Path]] = {}
    for ts, (s, r) in tests.items():
        dest_s = testsets_dir / f"{ts}.en"
        dest_r = testsets_dir / f"{ts}.fr"
        atomic_copy_file(s, dest_s)
        atomic_copy_file(r, dest_r)
        n_s, n_r = len(read_lines(dest_s)), len(read_lines(dest_r))
        if n_s != n_r:
            print(f"REFUSED: {ts}: {n_s} source lines vs {n_r} reference lines", file=sys.stderr)
            return 2
        test_abs[ts] = (dest_s, dest_r)
        test_meta[ts] = {
            "src": dest_s.relative_to(out).as_posix(),
            "ref": dest_r.relative_to(out).as_posix(),
            "src_sha256": sha256_file(dest_s),
            "ref_sha256": sha256_file(dest_r),
            "lines": n_s,
        }

    manifest_path = out / "outputs_manifest.json"
    sha_path = out / "outputs.sha256"
    existing: dict[tuple[str, str], dict] = {}
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for row in prev.get("rows", []):
                existing[(row["run"], row["testset"])] = row
        except (OSError, ValueError, KeyError):
            existing = {}

    cfg_sha_cache: dict[str, str] = {}

    def get_cfg_sha(p: Path) -> str:
        s = str(p)
        if s not in cfg_sha_cache:
            cfg_sha_cache[s] = sha256_file(p)
        return cfg_sha_cache[s]

    rows_by_key: dict[tuple[str, str], dict] = {}
    failures: list[str] = []
    lock = threading.Lock()

    def write_manifests(final_call: bool = False) -> None:
        ordered = sorted(rows_by_key.values(),
                         key=lambda x: (0 if x["condition"] == "baseline" else 1,
                                        x["condition"], x["seed"], x["testset"]))
        crosscheck = None
        if final_call and a.probe_tsv and Path(a.probe_tsv).is_file():
            recorded = read_probe_tsv(Path(a.probe_tsv))
            diffs = []
            for row in ordered:
                k = (row["condition"], str(row["seed"]), row["testset"])
                if k in recorded:
                    d = round(row["bleu"] - recorded[k], 4)
                    diffs.append({"condition": row["condition"], "seed": row["seed"],
                                  "testset": row["testset"], "recorded_bleu": recorded[k],
                                  "decoded_bleu": row["bleu"], "diff": d})
            exact = sum(abs(x["diff"]) < 1e-6 for x in diffs)
            worst = max((abs(x["diff"]) for x in diffs), default=0.0)
            crosscheck = {
                "probe_tsv": str(Path(a.probe_tsv).resolve()),
                "compared": len(diffs),
                "exact": exact,
                "max_abs_diff": worst,
                "mismatches": [x for x in diffs if abs(x["diff"]) >= 1e-6],
            }
        doc = {
            "probe": a.probe_name,
            "lr_scale": a.lr_scale,
            "beam": a.beam,
            "length_penalty": a.length_penalty,
            "max_src_tokens": a.max_src_tokens or None,
            "eval_script": a.eval_script,
            "eval_sha256": eval_sha,
            "controls_sha": want_sha,
            "allow_unpinned_flores": bool(a.allow_unpinned_flores),
            "test_rows_dropped": dropped_rows or None,
            "length_measured_in": length_measure,
            "testsets": test_meta,
            "rows": ordered,
            "bleu_crosscheck": crosscheck,
            "incomplete": incomplete,
            "failures": list(failures),
            "complete": bool(
                final_call
                and not incomplete
                and not failures
                and len(rows_by_key) == len(jobs)
                and all((j[0], j[3]) in rows_by_key for j in jobs)
            ),
        }
        atomic_write_text(manifest_path, json.dumps(doc, indent=1) + "\n")
        sha_lines = [f"{r['hyp_sha256']}  {r['hyp']}\n" for r in sorted(ordered, key=lambda x: x["hyp"])]
        atomic_write_text(sha_path, "".join(sha_lines))

    devices: "queue.Queue[int]" = queue.Queue()
    for i in range(max(1, a.jobs)):
        devices.put(i)

    def can_reuse(run_name: str, ts: str, ckpt: Path, cfg_path: Path) -> dict | None:
        prev = existing.get((run_name, ts))
        if not prev or not prev.get("hyp"):
            return None
        hyp = out / prev["hyp"]
        if not hyp.is_file():
            return None
        st = ckpt.stat()
        tm = test_meta[ts]
        if (prev.get("ckpt") == str(ckpt)
                and prev.get("ckpt_size") == st.st_size
                and prev.get("ckpt_mtime") == int(st.st_mtime)
                and prev.get("config_sha256") == get_cfg_sha(cfg_path)
                and prev.get("src_sha256") == tm["src_sha256"]
                and prev.get("ref_sha256") == tm["ref_sha256"]
                and prev.get("eval_sha256") == eval_sha
                and prev.get("beam") == a.beam
                and prev.get("length_penalty") == a.length_penalty
                and prev.get("lines") == tm["lines"]
                and sha256_file(hyp) == prev.get("hyp_sha256")):
            return prev
        return None

    def run_one(job):
        run_name, cond, seed, ts, ckpt, cfg_path = job
        dev = devices.get()
        hyp = out / f"{run_name}.{ts}.hyp"
        tmp_hyp = out / f"{run_name}.{ts}.hyp.tmp"
        tm = test_meta[ts]
        src_abs, ref_abs = test_abs[ts]
        try:
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": str(dev),
                "PYTHONPATH": os.pathsep.join(filter(None, [str(mt), os.environ.get("PYTHONPATH")])),
            }
            p = subprocess.run(
                [sys.executable, a.eval_script, "--ckpt", str(ckpt), "--config", str(cfg_path),
                 "--src", str(src_abs), "--ref", str(ref_abs), "--beam", a.beam,
                 "--length-penalty", a.length_penalty, "--out", str(tmp_hyp)],
                cwd=mt, capture_output=True, text=True, encoding="utf-8", env=env,
            )
        finally:
            devices.put(dev)
        m = BLEU_RE.search(p.stdout + p.stderr)
        if p.returncode != 0 or not m or not tmp_hyp.is_file():
            tmp_hyp.unlink(missing_ok=True)
            return job, None, (p.stdout + p.stderr)[-500:]
        n_hyp = len(read_lines(tmp_hyp))
        if n_hyp != tm["lines"]:
            tmp_hyp.unlink(missing_ok=True)
            return job, None, f"{n_hyp} hypotheses for {tm['lines']} source lines"
        os.replace(tmp_hyp, hyp)
        st = ckpt.stat()
        row = {
            "run": run_name,
            "condition": cond,
            "seed": seed,
            "testset": ts,
            "bleu": float(m.group(1)),
            "hyp": hyp.name,
            "hyp_sha256": sha256_file(hyp),
            "lines": n_hyp,
            "ckpt": str(ckpt),
            "ckpt_size": st.st_size,
            "ckpt_mtime": int(st.st_mtime),
            "config": str(cfg_path),
            "config_sha256": get_cfg_sha(cfg_path),
            "src_sha256": tm["src_sha256"],
            "ref_sha256": tm["ref_sha256"],
            "eval_sha256": eval_sha,
            "beam": a.beam,
            "length_penalty": a.length_penalty,
        }
        with lock:
            rows_by_key[(run_name, ts)] = row
            write_manifests(final_call=False)
        return job, row, None

    reused_jobs = []
    todo_jobs = []
    for j in jobs:
        run_name, cond, seed, ts, ckpt, cfg_path = j
        reused = can_reuse(run_name, ts, ckpt, cfg_path)
        if reused is not None:
            rows_by_key[(run_name, ts)] = reused
            reused_jobs.append((j, reused))
        else:
            todo_jobs.append(j)

    print(f"decoding {len(todo_jobs)} of {len(jobs)} (system, testset) pair(s) "
          f"({len(reused_jobs)} cached) into {out} on {max(1, a.jobs)} GPU(s) "
          f"[test sets: {', '.join(tests)}]", flush=True)
    done_i = 0
    for j, row in reused_jobs:
        done_i += 1
        print(f"[{done_i}/{len(jobs)}] {'cached':7s} {row['run']:34s} {row['testset']:14s} "
              f"BLEU {row['bleu']:6.2f}  sha256 {row['hyp_sha256'][:12]}", flush=True)

    if todo_jobs:
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            futs = [ex.submit(run_one, j) for j in todo_jobs]
            for fu in as_completed(futs):
                done_i += 1
                job, row, err = fu.result()
                if row is None:
                    msg = f"{job[1]} seed {job[2]} {job[3]}: {err}"
                    with lock:
                        failures.append(msg)
                    print(f"[{done_i}/{len(jobs)}] FAILED {msg}", flush=True)
                else:
                    print(f"[{done_i}/{len(jobs)}] {'decoded':7s} {row['run']:34s} {row['testset']:14s} "
                          f"BLEU {row['bleu']:6.2f}  sha256 {row['hyp_sha256'][:12]}", flush=True)

    with lock:
        write_manifests(final_call=True)
    final_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    cc = final_doc.get("bleu_crosscheck")
    if cc:
        print(f"BLEU cross-check vs {Path(cc['probe_tsv']).name}: "
              f"{cc['exact']}/{cc['compared']} exact, max |diff| = {cc['max_abs_diff']:.4f}")
        if cc.get("mismatches"):
            print(f"WARNING: BLEU cross-check found {len(cc['mismatches'])} mismatch(es) "
                  f"(probe TSV carries the deciding BLEU):")
            for m in cc["mismatches"]:
                print(f"  WARNING: {m['condition']} seed {m['seed']} {m['testset']}: "
                      f"decoded={m['decoded_bleu']:.2f} vs tsv={m['recorded_bleu']:.2f} "
                      f"(diff={m['diff']:+.4f})")
    if incomplete or failures or not final_doc.get("complete"):
        print(f"INCOMPLETE DECODE: {len(incomplete)} incomplete run(s), {len(failures)} failure(s); "
              f"kept {len(rows_by_key)} output(s) in {out}")
        return 1
    print(f"kept {len(rows_by_key)} decoded output(s) with sha256 in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
