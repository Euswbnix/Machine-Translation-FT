#!/usr/bin/env python3
"""E0.6 / E0.6-LR secondary metrics on CPU: chrF, chrF++ (sacrebleu) and ForgetGenUse (forgetgenuse.py).

Decision 11 (prereg_e06.md): chrF (char_order=6, beta=2, word_order=0), chrF++
(char_order=6, beta=2, word_order=2), and ForgetGenUse (Saunders & DeNeefe 2024, Eq 1:
sum L / sum r; tok=words, id_min_count=1) are computed on CPU from the kept decoded
outputs written by phase0/e06_decode.py. All secondary metrics are REPORTED ONLY and
DECIDE NOTHING; BLEU on newstest2014 stays the deciding measure.

Fail-closed:
  - verifies outputs_manifest.json is complete (unless --allow-incomplete);
  - verifies the sha256 and strict-'\\n' line count of every source, reference, and
    hypothesis file against outputs_manifest.json before scoring;
  - invokes phase0/next/cpu_items/item6_forgetting/forgetgenuse.py unmodified via
    subprocess, pinning --expect-src-sha and --expect-ref-sha from the manifest.

Usage:
  python phase0/e06_secondary.py --outputs-dir results/e06_outputs \\
      --data-dir data/phase0_e06 --out results/e06_secondary.json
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
DRAFT_TO_DISK = {v: k for k, v in DISK_TO_DRAFT.items()}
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
DEFAULT_FGU = Path(__file__).resolve().parent / "next" / "cpu_items" / "item6_forgetting" / "forgetgenuse.py"
CHRF_CHAR_ORDER = 6
CHRF_BETA = 2
CHRF_WORD_ORDER = 0
CHRFPP_WORD_ORDER = 2


def die(msg: str) -> None:
    sys.exit(f"REFUSED: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path: Path) -> list[str]:
    """Read lines split strictly on '\\n' (matching forgetgenuse.py and e06_decode.py)."""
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


def resolve_train_prefix(data_dir: Path, raw_cond: str, canon_cond: str) -> Path:
    candidates = []
    for nm in (raw_cond, DRAFT_TO_DISK.get(canon_cond), canon_cond):
        if nm and nm not in candidates:
            candidates.append(nm)
    for nm in candidates:
        en, fr = data_dir / f"{nm}.en", data_dir / f"{nm}.fr"
        if en.is_file() and fr.is_file():
            return data_dir / nm
    die(f"cannot find training files <set>.{{en,fr}} in {data_dir} for {canon_cond} (tried {candidates})")
    raise AssertionError("unreachable")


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


def fmt_msd(s: dict | None, digits: int = 2) -> str:
    if not s or s.get("mean") is None:
        return "-"
    m, sd = s["mean"], s["sd"]
    if sd is None:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f}±{sd:.{digits}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs-dir", required=True, type=Path,
                    help="directory containing outputs_manifest.json and .hyp files from e06_decode.py")
    ap.add_argument("--data-dir", required=True, type=Path,
                    help="built E0.6 data directory (<set>.en and <set>.fr, for ForgetGenUse ID/OOD)")
    ap.add_argument("--out", required=True, type=Path, help="output JSON path")
    ap.add_argument("--fgu-dir", type=Path, default=None,
                    help="directory for per-set forgetgenuse.py JSON outputs (default: <out_stem>_forgetgenuse)")
    ap.add_argument("--testsets", default=None,
                    help="comma list of test sets to score (default: all test sets in outputs_manifest.json)")
    ap.add_argument("--fgu-testsets", default=None,
                    help="comma list of test sets for ForgetGenUse (default: all scored test sets)")
    ap.add_argument("--fgu-tok", default="words", choices=("words", "words_cased", "spm"),
                    help="tokeniser passed to forgetgenuse.py --tok (default: words)")
    ap.add_argument("--spm", type=Path, default=None,
                    help="SentencePiece model passed to forgetgenuse.py --spm (required for --fgu-tok spm)")
    ap.add_argument("--id-min-count", type=int, default=1,
                    help="passed to forgetgenuse.py --id-min-count (default: 1)")
    ap.add_argument("--forgetgenuse", type=Path, default=DEFAULT_FGU,
                    help="path to forgetgenuse.py")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="score even if outputs_manifest.json says complete=false")
    a = ap.parse_args(argv)

    try:
        import sacrebleu
        from sacrebleu.metrics import CHRF
    except ImportError as exc:
        die(f"sacrebleu is required for chrF / chrF++: {exc}")

    if not a.forgetgenuse.is_file():
        die(f"forgetgenuse.py not found at {a.forgetgenuse}")
    if a.fgu_tok == "spm" and a.spm is None:
        die("--fgu-tok spm requires --spm")

    out_dir = a.outputs_dir.expanduser().resolve()
    data_dir = a.data_dir.expanduser().resolve()
    mp = out_dir / "outputs_manifest.json"
    if not mp.is_file():
        die(f"missing {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not manifest.get("complete") and not a.allow_incomplete:
        die(f"{mp} has complete=false (pass --allow-incomplete to score partial outputs)")

    probe = manifest.get("probe") if manifest.get("probe") is not None else "e06"
    lr_scale = manifest.get("lr_scale")
    experiment = "E0.6-LR" if str(probe).startswith("e06lr") else "E0.6"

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
    fgu_testsets = (list(dict.fromkeys(t.strip() for t in a.fgu_testsets.split(",") if t.strip()))
                    if a.fgu_testsets else list(testsets))
    bad_fgu = [t for t in fgu_testsets if t not in testsets]
    if bad_fgu:
        die(f"--fgu-testsets must be a subset of scored testsets: {', '.join(bad_fgu)}")

    # Verify source and reference files against outputs_manifest.json
    ts_data: dict[str, dict] = {}
    for ts in testsets:
        tm = manifest["testsets"][ts]
        src_p = resolve_testset_file(out_dir, tm["src"], ts, "en")
        ref_p = resolve_testset_file(out_dir, tm["ref"], ts, "fr")
        s_sha, r_sha = sha256_file(src_p), sha256_file(ref_p)
        if s_sha != tm["src_sha256"]:
            die(f"{ts}: src sha256 mismatch ({s_sha[:12]} != {tm['src_sha256'][:12]})")
        if r_sha != tm["ref_sha256"]:
            die(f"{ts}: ref sha256 mismatch ({r_sha[:12]} != {tm['ref_sha256'][:12]})")
        s_lines, r_lines = read_lines(src_p), read_lines(ref_p)
        if len(s_lines) != tm["lines"] or len(r_lines) != tm["lines"]:
            die(f"{ts}: line count mismatch against manifest ({len(s_lines)}/{len(r_lines)} vs {tm['lines']})")
        ts_data[ts] = {"src_path": src_p, "ref_path": ref_p, "src_sha256": s_sha, "ref_sha256": r_sha,
                       "ref_lines": r_lines, "lines": tm["lines"]}

    # Group and verify all hypothesis files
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
            die(f"{hyp_p}: sha256 mismatch ({h_sha[:12]} != {row['hyp_sha256'][:12]})")
        h_lines = read_lines(hyp_p)
        if len(h_lines) != ts_data[ts]["lines"]:
            die(f"{hyp_p}: {len(h_lines)} lines, expected {ts_data[ts]['lines']}")
        c = canon(row["condition"])
        by_ts_cond[ts][c].append({
            "run": row["run"],
            "condition": c,
            "raw_condition": row["condition"],
            "seed": str(row["seed"]),
            "hyp_path": hyp_p,
            "hyp_name": row["hyp"],
            "hyp_sha256": h_sha,
            "hyp_lines": h_lines,
        })

    chrf_metric = CHRF(char_order=CHRF_CHAR_ORDER, word_order=CHRF_WORD_ORDER, beta=CHRF_BETA)
    chrfpp_metric = CHRF(char_order=CHRF_CHAR_ORDER, word_order=CHRFPP_WORD_ORDER, beta=CHRF_BETA)
    chrf_sig: str | None = None
    chrfpp_sig: str | None = None

    fgu_dir = (a.fgu_dir.expanduser().resolve() if a.fgu_dir
               else (a.out.expanduser().resolve().parent / f"{a.out.stem}_forgetgenuse"))
    fgu_dir.mkdir(parents=True, exist_ok=True)

    results_out: dict[str, dict] = {}
    for ts in testsets:
        if not by_ts_cond[ts]:
            die(f"{ts}: no hypothesis rows in {mp}")
        td = ts_data[ts]
        refs = [td["ref_lines"]]
        conds = sorted(by_ts_cond[ts].keys(), key=cond_sort_key)
        base_rows = by_ts_cond[ts].get("baseline", [])
        if ts in fgu_testsets and len(base_rows) != 1:
            die(f"{ts}: ForgetGenUse requires exactly 1 baseline output, found {len(base_rows)}")
        base_hyp_path = base_rows[0]["hyp_path"] if base_rows else None

        ts_res: dict[str, dict] = {}
        for c in conds:
            entries = sorted(by_ts_cond[ts][c], key=lambda e: seed_sort_key(e["seed"]))
            per_seed: list[dict] = []
            for e in entries:
                s_chrf = float(chrf_metric.corpus_score(e["hyp_lines"], refs).score)
                s_chrfpp = float(chrfpp_metric.corpus_score(e["hyp_lines"], refs).score)
                if chrf_sig is None:
                    chrf_sig = str(chrf_metric.get_signature())
                    chrfpp_sig = str(chrfpp_metric.get_signature())
                per_seed.append({
                    "run": e["run"],
                    "seed": e["seed"],
                    "hyp": e["hyp_name"],
                    "hyp_sha256": e["hyp_sha256"],
                    "chrf": s_chrf,
                    "chrfpp": s_chrfpp,
                    "forgetgenuse": None,
                })

            fgu_json_rel = None
            if ts in fgu_testsets and c != "baseline":
                ft_prefix = resolve_train_prefix(data_dir, entries[0]["raw_condition"], c)
                fgu_out = fgu_dir / f"{ts}__{entries[0]['raw_condition']}.json"
                cmd = [
                    sys.executable, str(a.forgetgenuse),
                    "--src", str(td["src_path"]),
                    "--ref", str(td["ref_path"]),
                    "--base-hyp", str(base_hyp_path),
                    "--ft-hyp", *[str(e["hyp_path"]) for e in entries],
                    "--ft-train", str(ft_prefix),
                    "--out", str(fgu_out),
                    "--label", f"{c}_{ts}",
                    "--tok", a.fgu_tok,
                    "--id-min-count", str(a.id_min_count),
                    "--expect-src-sha", td["src_sha256"],
                    "--expect-ref-sha", td["ref_sha256"],
                ]
                if a.spm is not None:
                    cmd += ["--spm", str(a.spm.expanduser().resolve())]
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
                if proc.returncode != 0 or not fgu_out.is_file():
                    die(f"forgetgenuse.py failed for {c} on {ts}:\n{(proc.stdout + proc.stderr)[-600:]}")
                fgu_doc = json.loads(fgu_out.read_text(encoding="utf-8"))
                fgu_runs = fgu_doc.get("runs", [])
                if len(fgu_runs) != len(entries):
                    die(f"forgetgenuse.py returned {len(fgu_runs)} runs for {c} on {ts}, expected {len(entries)}")
                for rec, e, frun in zip(per_seed, entries, fgu_runs):
                    if frun.get("sha256") != e["hyp_sha256"]:
                        die(f"forgetgenuse.py sha256 mismatch for {e['hyp_name']}")
                    rr = frun["results"]
                    rec["forgetgenuse"] = {
                        "All": rr["All"]["forgetgenuse"],
                        "ID": rr["ID"]["forgetgenuse"],
                        "OOD": rr["OOD"]["forgetgenuse"],
                        "All_per_base_correct": rr["All"]["forgetgenuse_per_base_correct"],
                        "ID_per_base_correct": rr["ID"]["forgetgenuse_per_base_correct"],
                        "OOD_per_base_correct": rr["OOD"]["forgetgenuse_per_base_correct"],
                        "All_macro": rr["All"]["forgetgenuse_macro"],
                        "ID_macro": rr["ID"]["forgetgenuse_macro"],
                        "OOD_macro": rr["OOD"]["forgetgenuse_macro"],
                        "ref_occ_share_ID": rr.get("ref_occ_share_ID"),
                    }
                fgu_json_rel = str(fgu_out)

            summary = {
                "chrf": summarize([x["chrf"] for x in per_seed]),
                "chrfpp": summarize([x["chrfpp"] for x in per_seed]),
            }
            if ts in fgu_testsets and c != "baseline":
                for k in ("All", "ID", "OOD", "All_per_base_correct", "ID_per_base_correct",
                          "OOD_per_base_correct", "All_macro", "ID_macro", "OOD_macro"):
                    vals = [x["forgetgenuse"][k] for x in per_seed
                            if x["forgetgenuse"] is not None and x["forgetgenuse"][k] is not None]
                    summary[f"forgetgenuse_{k}"] = summarize(vals)
            ts_res[c] = {
                "raw_condition": entries[0]["raw_condition"],
                "seeds": per_seed,
                "summary": summary,
                "forgetgenuse_json": fgu_json_rel,
            }
        results_out[ts] = {
            "src": str(td["src_path"]),
            "ref": str(td["ref_path"]),
            "src_sha256": td["src_sha256"],
            "ref_sha256": td["ref_sha256"],
            "lines": td["lines"],
            "sets": ts_res,
        }

    doc = {
        "experiment": experiment,
        "probe": probe,
        "lr_scale": lr_scale,
        "deciding": False,
        "note": "Secondary CPU metrics (Decision 11): reported only and decide nothing; BLEU on newstest2014 decides.",
        "device": "cpu",
        "outputs_dir": str(out_dir),
        "outputs_manifest_sha256": sha256_file(mp),
        "data_dir": str(data_dir),
        "sacrebleu_version": getattr(sacrebleu, "__version__", "unknown"),
        "chrf_settings": {
            "char_order": CHRF_CHAR_ORDER,
            "beta": CHRF_BETA,
            "chrf_word_order": CHRF_WORD_ORDER,
            "chrfpp_word_order": CHRFPP_WORD_ORDER,
        },
        "signatures": {
            "chrf": chrf_sig,
            "chrfpp": chrfpp_sig,
        },
        "forgetgenuse": {
            "script": str(a.forgetgenuse.resolve()),
            "script_sha256": sha256_file(a.forgetgenuse),
            "tok": a.fgu_tok,
            "tok_rule": (
                "lowercased \\w+" if a.fgu_tok == "words"
                else ("\\w+ (case kept)" if a.fgu_tok == "words_cased" else "SentencePiece")
            ),
            "id_min_count": a.id_min_count,
            "id_definition": "target-side token types occurring >= id_min_count times in the system's own fine-tuning set",
            "base_hypothesis": "baseline re-evaluated on the same box",
            "primary_definition": "Saunders & DeNeefe (2024) Eq 1: sum L / sum r (lost correct uses over reference token occurrences, for All/ID/OOD)",
            "variants_not_registered": [
                "forgetgenuse_per_base_correct (sum L / sum B)",
                "forgetgenuse_macro (mean over base-correct types of sum L / sum B)",
            ],
        },
        "testsets": results_out,
    }
    atomic_write_json(a.out.expanduser().resolve(), doc)

    # Human-readable report
    print(f"{experiment} SECONDARY METRICS (CPU ONLY; REPORTED ONLY, DECIDES NOTHING)")
    print(f"  probe / lr_scale  : {probe} / {lr_scale}")
    print(f"  sacrebleu version : {doc['sacrebleu_version']}")
    print(f"  chrF   signature  : {chrf_sig}")
    print(f"  chrF++ signature  : {chrfpp_sig}")
    print(f"  ForgetGenUse      : via {a.forgetgenuse.name} (Eq 1: sum L / sum r; "
          f"tok={a.fgu_tok}, id_min_count={a.id_min_count})")
    for ts in testsets:
        print(f"\n=== {ts} ({ts_data[ts]['lines']} lines) ===")
        print(f"  {'set':<16s} {'n':>2s}  {'chrF':>13s}  {'chrF++':>13s}  "
              f"{'FGU_All':>15s}  {'FGU_ID':>15s}  {'FGU_OOD':>15s}")
        print("  " + "-" * 96)
        for c, info in results_out[ts]["sets"].items():
            sm = info["summary"]
            print(f"  {c:<16s} {sm['chrf']['n']:2d}  {fmt_msd(sm['chrf'], 2):>13s}  "
                  f"{fmt_msd(sm['chrfpp'], 2):>13s}  "
                  f"{fmt_msd(sm.get('forgetgenuse_All'), 4):>15s}  "
                  f"{fmt_msd(sm.get('forgetgenuse_ID'), 4):>15s}  "
                  f"{fmt_msd(sm.get('forgetgenuse_OOD'), 4):>15s}")
        if ts in fgu_testsets:
            print(f"\n  ForgetGenUse variants ({ts}; NOT the registered measure — registered is Eq 1 above):")
            print(f"  {'set':<16s} {'n':>2s}  {'per_base_All':>15s}  {'per_base_ID':>15s}  "
                  f"{'per_base_OOD':>15s}  {'macro_All':>15s}  {'macro_ID':>15s}  {'macro_OOD':>15s}")
            print("  " + "-" * 120)
            for c, info in results_out[ts]["sets"].items():
                sm = info["summary"]
                n_fgu = sm.get("forgetgenuse_All", {}).get("n", 0)
                print(f"  {c:<16s} {n_fgu:2d}  "
                      f"{fmt_msd(sm.get('forgetgenuse_All_per_base_correct'), 4):>15s}  "
                      f"{fmt_msd(sm.get('forgetgenuse_ID_per_base_correct'), 4):>15s}  "
                      f"{fmt_msd(sm.get('forgetgenuse_OOD_per_base_correct'), 4):>15s}  "
                      f"{fmt_msd(sm.get('forgetgenuse_All_macro'), 4):>15s}  "
                      f"{fmt_msd(sm.get('forgetgenuse_ID_macro'), 4):>15s}  "
                      f"{fmt_msd(sm.get('forgetgenuse_OOD_macro'), 4):>15s}")
        print(f"\n  per-seed ({ts}):")
        print(f"  {'set':<16s} {'seed':>4s}  {'chrF':>7s}  {'chrF++':>7s}  "
              f"{'FGU_All':>8s}  {'FGU_ID':>8s}  {'FGU_OOD':>8s}  hyp_sha256")
        for c, info in results_out[ts]["sets"].items():
            for s in info["seeds"]:
                fg = s["forgetgenuse"]
                f_all = "-" if not fg or fg["All"] is None else f"{fg['All']:.4f}"
                f_id = "-" if not fg or fg["ID"] is None else f"{fg['ID']:.4f}"
                f_ood = "-" if not fg or fg["OOD"] is None else f"{fg['OOD']:.4f}"
                print(f"  {c:<16s} {s['seed']:>4s}  {s['chrf']:7.2f}  {s['chrfpp']:7.2f}  "
                      f"{f_all:>8s}  {f_id:>8s}  {f_ood:>8s}  {s['hyp_sha256'][:12]}")
    print(f"\nwrote {a.out.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
