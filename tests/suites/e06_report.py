"""E0.6 report, Holm-Bonferroni column, E0.6-LR report, and probe_run.sh rate parameter.

Tests in the style of tests/suites/e05.py:
  - independent hand-written arithmetic verification of Holm-Bonferroni adjustment
    (including step-down monotonicity, capping at 1.0, ties, permutation invariance,
    and proving the Holm column decides nothing in e06_report.py);
  - all pre-stated E0.6 outcomes (P, Q1', Q2', N+/N0/N- with full-gap vs not-at-full-gap,
    S+/S0/S-, all six Joint (N, S) cases, C1-beyond-coverage, C1-beyond-duplicates,
    C1-beyond-both, V, bridge/precondition gating, heldout_un in-domain reading,
    dev-BLEU curve, token accounting, disk-vs-draft name aliasing, and fail-closed exits);
  - all four E0.6-LR Q1 outcomes, Q2 at both rates, descriptive three-point table, and
    fail-closed exits;
  - probe_run.sh's LR parameter: unset produces byte-identical behaviour to LR=1 (no
    --lr-scales flag passed to e03_run_matrix.py, --lr-scale 1 everywhere), LR=0.15 and
    LR=0.4 propagate cleanly (with --lr-scales 0.4 to e03_run_matrix.py), invalid LR is
    refused, and e03_run_matrix.py without --lr-scales is unchanged.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

DISK_NAME = {
    "ft_un_div": "ft_un_div",
    "ft_un_rep": "ft_un_rep",
    "ft_un_random": "ft_un_random",
    "R0": "ft_un_r0",
    "A_narrow": "ft_un_a_narrow",
    "div_narrow": "ft_un_div_narrow",
    "rep_dedup": "ft_un_rep_dedup",
    "div_dd": "ft_un_div_dd",
    "div_narrow_dd": "ft_un_div_narrow_dd",
}


def t(m):
    """5-seed spread with exact mean m, s^2 = 0.00625, sd = 0.079057; two t() arms have
    exact se = 0.05, exact df = 8, crit = 2.3060, bound = 0.1153."""
    return [m, m + 0.1, m - 0.1, m + 0.05, m - 0.05]


def flat(m):
    """5-seed spread with mean m and smaller sd = 0.038079."""
    return [m + 0.05, m - 0.05, m, m + 0.02, m - 0.02]


def wide(m):
    """5-seed spread with mean m and 5x larger sd = 0.395285."""
    return [m, m + 0.5, m - 0.5, m + 0.25, m - 0.25]


def write_tsv(path, vals, baseline=(("newstest2014", 35.31), ("heldout_un", 46.83)),
              use_disk_names=True, extra_ts=None, seeds=(42, 1, 2, 3, 4)):
    """Write a 4-column probe TSV. vals maps draft (or raw) condition -> list of news BLEUs."""
    lines = ["condition\tseed\ttestset\tbleu"]
    lines += [f"baseline\t-\t{ts}\t{b:.2f}" for ts, b in baseline]
    for cond, xs in vals.items():
        nm = DISK_NAME.get(cond, cond) if use_disk_names else cond
        for i, v in enumerate(xs):
            sd = seeds[i] if i < len(seeds) else 100 + i
            lines.append(f"{nm}\t{sd}\tnewstest2014\t{v:.2f}")
    if extra_ts:
        for ts, tvals in extra_ts.items():
            for cond, xs in tvals.items():
                nm = DISK_NAME.get(cond, cond) if use_disk_names else cond
                for i, v in enumerate(xs):
                    sd = seeds[i] if i < len(seeds) else 100 + i
                    lines.append(f"{nm}\t{sd}\t{ts}\t{v:.2f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_report(ctx, *args):
    p = subprocess.run([ctx.PY, str(ctx.ROOT / "phase0/e06_report.py"), *map(str, args)],
                       capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def suite(ctx):
    d = ctx.d
    e06 = load_module("e06_report_t", ctx.ROOT / "phase0/e06_report.py")
    ps = load_module("probe_stats_e06_t", ctx.ROOT / "phase0/probe_stats.py")

    # =========================================================================
    # 1. Holm-Bonferroni: hand-written arithmetic & properties
    # =========================================================================
    # Case 1 (strictly increasing products, no cap):
    #   sorted: N=0.008 (x6=0.048), C1d=0.011 (x5=0.055), C1c=0.015 (x4=0.060),
    #           S=0.040 (x3=0.120), C1b=0.250 (x2=0.500), V=0.600 (x1=0.600)
    p1 = {"N": 0.008, "S": 0.040, "C1-beyond-coverage": 0.015,
          "C1-beyond-duplicates": 0.011, "C1-beyond-both": 0.250, "V": 0.600}
    exp1 = {"N": 6 * 0.008, "C1-beyond-duplicates": 5 * 0.011,
            "C1-beyond-coverage": 4 * 0.015, "S": 3 * 0.040,
            "C1-beyond-both": 2 * 0.250, "V": 1 * 0.600}
    got1 = e06.holm_adjust(p1)
    ctx.check("Holm case 1 matches hand-written arithmetic (6 primary contrasts)",
              all(abs(got1[k] - exp1[k]) < 1e-12 for k in exp1), f"got={got1} exp={exp1}")

    # Case 2 (step-down monotonicity binds AND cap at 1.0 binds):
    #   0.010*6 = 0.060
    #   0.011*5 = 0.055 -> cummax(0.060, 0.055) = 0.060
    #   0.012*4 = 0.048 -> cummax(0.060, 0.048) = 0.060
    #   0.400*3 = 1.200 -> min(1.0, 1.200) = 1.000
    #   0.600*2 = 1.200 -> 1.000
    #   0.800*1 = 0.800 -> cummax -> 1.000
    p2 = {"N": 0.010, "S": 0.011, "C1-beyond-coverage": 0.012,
          "C1-beyond-duplicates": 0.400, "C1-beyond-both": 0.600, "V": 0.800}
    exp2 = {"N": 0.060, "S": 0.060, "C1-beyond-coverage": 0.060,
            "C1-beyond-duplicates": 1.0, "C1-beyond-both": 1.0, "V": 1.0}
    got2 = e06.holm_adjust(p2)
    ctx.check("Holm case 2 enforces step-down monotonicity (cummax) and caps at 1.0",
              all(abs(got2[k] - exp2[k]) < 1e-12 for k in exp2), f"got={got2} exp={exp2}")

    # Case 3 (ties and input-order invariance):
    #   a=0.02 (x6=0.12), b=0.02 (x5=0.10 -> cummax 0.12),
    #   c=0.04 (x4=0.16), d=0.04 (x3=0.12 -> cummax 0.16),
    #   e=0.20 (x2=0.40), f=0.50 (x1=0.50)
    p3 = {"a": 0.02, "b": 0.02, "c": 0.04, "d": 0.04, "e": 0.20, "f": 0.50}
    p3_rev = dict(reversed(list(p3.items())))
    got3, got3_rev = e06.holm_adjust(p3), e06.holm_adjust(p3_rev)
    exp3 = {"a": 0.12, "b": 0.12, "c": 0.16, "d": 0.16, "e": 0.40, "f": 0.50}
    ctx.check("Holm ties get identical adjusted values and are invariant to input order",
              all(abs(got3[k] - exp3[k]) < 1e-12 and got3[k] == got3_rev[k] for k in exp3),
              f"got={got3} rev={got3_rev}")

    # End-to-end CLI Holm verification: N and S have gap=+0.13 (raw p ≈ 0.0316 < 0.05 -> DETECTED),
    # while 6 * 0.0316 ≈ 0.190 >= 0.05 -> proves Holm decides NOTHING and matches independent math.
    holm_cli = {
        "R0": t(34.00), "A_narrow": t(33.87), "ft_un_div": t(33.74), "ft_un_random": t(34.80),
        "div_narrow": t(33.74), "ft_un_rep": t(33.73),
        "div_dd": t(33.00), "div_narrow_dd": t(33.00), "rep_dedup": t(33.00),
    }
    p_n_indep = ps.contrast(t(34.00), t(33.87))["p"]
    holm_n_indep = min(1.0, 6.0 * p_n_indep)
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/holm_cli.tsv", holm_cli))
    ctx.check("Holm column matches independent arithmetic and decides nothing (p<0.05 clears even with Holm>=0.05)",
              rc == 0 and p_n_indep < 0.05 and holm_n_indep >= 0.15
              and f"Holm p = {holm_n_indep:.3f}" in out
              and "JOINT (N, S) — N+ and S+: both contribute" in out,
              f"rc={rc} p={p_n_indep:.4f} holm={holm_n_indep:.4f} {out[-900:]}")

    # =========================================================================
    # 2. E0.6 main report: all contrasts, readings, gating, and fail-closed checks
    # =========================================================================
    good = {
        "R0": t(35.00), "A_narrow": t(33.50), "ft_un_random": t(34.50),
        "ft_un_div": t(33.45), "div_narrow": t(32.50), "ft_un_rep": t(30.50),
        "div_dd": t(33.20), "div_narrow_dd": t(32.40), "rep_dedup": t(31.00),
    }
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/good_disk.tsv", good, use_disk_names=True))
    ctx.check("E0.6 accepts on-disk ft_un_* names (e06_build SET_FILE) and names all primary outcomes",
              rc == 0
              and "P — HOLDS" in out
              and "Q1' — REPLICATES E0.5" in out
              and "Q2' — REPLICATES E0.5" in out
              and "N — N+ at the full gap" in out
              and "S — S0 (not detected)" in out
              and "JOINT (N, S) — N+ at the full gap and S0" in out
              and "C1-beyond-coverage — YES" in out
              and "C1-beyond-duplicates — YES" in out
              and "C1-beyond-both — YES" in out
              and "Note (C1 pair): both C1-beyond-coverage and C1-beyond-duplicates are YES" in out
              and "V — DETECTED" in out,
              f"rc={rc} {out[-1200:]}")

    rc_dr, out_dr = run_report(ctx, "--results", write_tsv(d / "r/good_draft.tsv", good, use_disk_names=False))
    ctx.check("E0.6 also accepts draft names (R0, A_narrow, ...) with identical outcomes",
              rc_dr == 0 and "JOINT (N, S) — N+ at the full gap and S0" in out_dr
              and "C1-beyond-both — YES" in out_dr, f"rc={rc_dr} {out_dr[-500:]}")

    # Mixing both ft_un_r0 and R0 in one TSV must fail closed (exit 2)
    mixed = write_tsv(d / "r/mixed.tsv", good, use_disk_names=True)
    with open(mixed, "a", encoding="utf-8") as f:
        f.write("R0\t99\tnewstest2014\t35.00\n")
    rc, out = run_report(ctx, "--results", mixed)
    ctx.check("mixing on-disk and draft alias for the same set -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out, f"rc={rc} {out[-300:]}")

    # Joint (N, S) case 2: N+ not at the full gap and S0 (P=1.70 outside N's CI [1.38, 1.62])
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/n_not_full_s0.tsv",
        {**good, "R0": t(35.00), "A_narrow": t(33.50), "ft_un_div": wide(33.30), "ft_un_random": t(34.80)},
    ))
    ctx.check("N+ not at the full gap and S0 when P lies outside N's 95% Welch CI while S is S0",
              rc == 0 and "N — N+ not at the full gap" in out
              and "JOINT (N, S) — N+ not at the full gap and S0" in out
              and "consistent with the whole gap P" not in out,
              f"rc={rc} {out[-900:]}")

    # Joint (N, S) case 3: N0 and S+
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/n0_splus.tsv",
        {**good, "R0": t(35.00), "A_narrow": flat(35.00), "ft_un_div": t(33.50)},
    ))
    ctx.check("N0 and S+ prints N's bound and notes S may partly absorb a vocabulary effect",
              rc == 0 and "N — N0 (not detected)" in out and "S — S+ (detected)" in out
              and "JOINT (N, S) — N0 and S+" in out and "partly absorb a vocabulary effect" in out,
              f"rc={rc} {out[-800:]}")

    # Joint (N, S) case 4: N+ and S+ (both contribute, never a share)
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/nplus_splus.tsv",
        {**good, "R0": t(35.00), "A_narrow": t(34.20), "ft_un_div": t(33.40)},
    ))
    ctx.check("N+ and S+: N is not at the full gap, both contribute, never as a share",
              rc == 0 and "N — N+ not at the full gap" in out and "S — S+ (detected)" in out
              and "JOINT (N, S) — N+ and S+: both contribute" in out and "never as a share" in out,
              f"rc={rc} {out[-800:]}")

    # Joint (N, S) case 5: N0 and S0 while P holds
    # R0=t(34.00), A_narrow=wide(33.75), ft_un_div=t(33.50):
    #   P = +0.50 (t=10.0, holds); N = +0.25 (< wide noise 0.395 -> N0); S = +0.25 (< 0.395 -> S0).
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/n0_s0.tsv",
        {**good, "R0": t(34.00), "A_narrow": wide(33.75), "ft_un_div": t(33.50), "ft_un_random": t(34.50)},
    ))
    ctx.check("N0 and S0 while P holds: design could not divide the gap, both bounds printed",
              rc == 0 and "P — HOLDS" in out and "JOINT (N, S) — N0 and S0: the design could not divide" in out,
              f"rc={rc} {out[-800:]}")

    # Joint (N, S) case 6: N- (reversed) -> no joint reading
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/n_rev.tsv",
        {**good, "R0": t(34.50), "A_narrow": t(35.50), "ft_un_div": t(33.50)},
    ))
    ctx.check("N- reversed: direction alone, no joint reading offered",
              rc == 0 and "N — N- (reversed)" in out
              and "JOINT (N, S) — no joint reading offered (N-, S+)" in out,
              f"rc={rc} {out[-800:]}")

    # Gating: precondition P not detected -> N and S by letter alone, no narrowness reading
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/p_null.tsv",
        {**good, "R0": flat(33.45), "A_narrow": t(32.50), "ft_un_div": t(33.45), "ft_un_random": t(34.50)},
    ))
    ctx.check("P not detected -> N and S reported by letter alone, no narrowness/joint reading",
              rc == 0 and "P — NOT DETECTED" in out and "reported by letter alone" in out
              and "JOINT (N, S) — no joint reading offered" in out
              and "Saunders & DeNeefe" not in out.split("\nN —")[1].split("C1-beyond-coverage")[0],
              f"rc={rc} {out[-900:]}")

    # Gating: bridge Q2' not detected (even though P holds and N is N+) -> N and S by letter alone
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/q2_null.tsv",
        {**good, "ft_un_random": flat(33.45)},
    ))
    ctx.check("Q2' not detected while P holds -> N and S by letter alone, no joint reading",
              rc == 0 and "P — HOLDS" in out and "Q2' — NOT DETECTED" in out
              and "bridge Q2' did not replicate E0.5" in out
              and "JOINT (N, S) — no joint reading offered" in out
              and "consistent with the whole gap P" not in out,
              f"rc={rc} {out[-900:]}")

    # Gating: bridge Q1' not detected -> all three C1 contrasts by verdict label alone, no repetition reading;
    # V is ungated by Q1' and reports C1-beyond-coverage beside it by verdict label alone.
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/q1_null.tsv",
        {**good, "ft_un_rep": flat(33.45)},
    ))
    ctx.check("Q1' not detected -> all three C1 contrasts reported by verdict label alone; V stays ungated",
              rc == 0 and "Q1' — NOT DETECTED" in out
              and "verdict labels alone" in out
              and out.count("reported by verdict label alone") == 3
              and out.count("bridge Q1' did not replicate E0.5") == 3
              and "V — DETECTED" in out and "verdict label alone, Q1' failed" in out
              and "answers objection 1" not in out and "Just deduplicate" not in out,
              f"rc={rc} {out[-1100:]}")

    # C1 not-detected and reversed branches, and V not-detected / reversed branches
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/c1_null_rev.tsv",
        {**good, "div_narrow": flat(30.50), "div_dd": flat(31.00), "div_narrow_dd": t(29.50)},
    ))
    ctx.check("C1-beyond-coverage NOT DETECTED triggers correction notice; C1-beyond-duplicates NOT DETECTED; C1-beyond-both REVERSED",
              rc == 0
              and "C1-beyond-coverage — NOT DETECTED" in out
              and "cannot be separated from coverage" in out
              and "C1-beyond-duplicates — NOT DETECTED" in out
              and "does not show that deduplication suffices" in out
              and "C1-beyond-both — REVERSED" in out,
              f"rc={rc} {out[-1100:]}")

    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/v_null_rev.tsv",
        {**good, "div_narrow": t(34.50)},
    ))
    ctx.check("V REVERSED when div_narrow beats ft_un_div (reported by direction alone)",
              rc == 0 and "V — REVERSED" in out and "Reported by direction alone" in out,
              f"rc={rc} {out[-600:]}")

    # heldout_un in-domain reading (only when ft_un_div detected below A_narrow; never a verdict)
    ho_det = {k: t(45.0) for k in good}
    ho_det["A_narrow"] = t(46.0)
    ho_det["ft_un_div"] = t(44.5)
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/ho_det.tsv", good, extra_ts={"heldout_un": ho_det}))
    ctx.check("heldout_un prints the one pre-stated reading (never a verdict) when ft_un_div < A_narrow",
              rc == 0 and "in-domain reading (reading only, never a verdict)" in out
              and "not explained by source word-type count alone" in out, f"rc={rc} {out[-1400:]}")

    ho_null = {k: t(45.0) for k in good}
    ho_null["A_narrow"] = flat(45.0)
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/ho_null.tsv", good, extra_ts={"heldout_un": ho_null}))
    ctx.check("heldout_un offers no in-domain reading when A_narrow vs ft_un_div is not detected",
              rc == 0 and "no in-domain reading offered" in out
              and "not explained by source word-type count alone" not in out, f"rc={rc} {out[-1400:]}")

    # Token accounting + dev-BLEU curve
    ptok = write_tsv(d / "tok/e06.tsv", good, use_disk_names=True)
    exact_tok = {
        "ft_un_div": 70_000_000, "ft_un_rep": 68_400_000, "ft_un_random": 71_000_000,
        "ft_un_r0": 71_500_000, "ft_un_a_narrow": 70_200_000, "ft_un_div_narrow": 69_900_000,
        "ft_un_rep_dedup": 68_000_000, "ft_un_div_dd": 69_600_000, "ft_un_div_narrow_dd": 69_500_000,
    }
    seeds = (42, 1, 2, 3, 4)
    ptok.with_suffix(".meta.json").write_text(json.dumps(
        {"budget": {f"{c} {sd}": {"applied_target_tokens": v} for c, v in exact_tok.items() for sd in seeds}}
    ), encoding="utf-8")
    ld = d / "tok/logs"
    ld.mkdir(parents=True, exist_ok=True)
    for cnd, v in exact_tok.items():
        for sd in seeds:
            base_dev = 31.0 if "rep" not in cnd else 29.0
            trace = "".join(f"Step {106000 + 1000 * k} | Valid BLEU: {base_dev - 1.0 * k:.2f}\n" for k in range(10))
            (ld / f"{cnd}_lr1_s{sd}_st2.log").write_text(
                trace + f"Step 115000 | Tok(applied) {v / 1e9:.4f}B\n", encoding="utf-8"
            )
    rc, out = run_report(ctx, "--results", ptok, "--logdir", ld)
    ctx.check("token imbalance >2% with steep dev slope QUALIFIES verdict, and DEV-BLEU CURVE is printed",
              rc == 0 and "tokens applied, Q1' (exact counts)" in out
              and "QUALIFIES the outcome" in out and "[QUALIFIED (Q1'):" in out
              and "DEV-BLEU CURVE" in out and "106000" in out and "115000" in out,
              f"rc={rc} {out[-1500:]}")

    # Fail-closed checks (exit 2)
    rc, out = run_report(ctx, "--results", d / "r/nonexistent.tsv")
    ctx.check("missing TSV -> NO DECISION (exit 2)", rc == 2 and "NO DECISION" in out, f"rc={rc}")
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/eight.tsv", {k: v for k, v in good.items() if k != "div_narrow_dd"}))
    ctx.check("8 of 9 sets (missing div_narrow_dd) -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "div_narrow_dd" in out, f"rc={rc} {out[-300:]}")
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/three_seeds.tsv", {**good, "R0": t(35.0)[:3]}))
    ctx.check("3 of 5 seeds on one set -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "3 of 5" in out, f"rc={rc} {out[-300:]}")
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/nobase.tsv", good, baseline=(("heldout_un", 46.83),)))
    ctx.check("missing baseline on newstest2014 -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "baseline" in out, f"rc={rc} {out[-300:]}")
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/zero_var.tsv", {**good, "R0": [35.0] * 5, "A_narrow": [33.5] * 5}))
    ctx.check("zero variance on both sides of N -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "Welch undefined" in out, f"rc={rc} {out[-300:]}")

    # =========================================================================
    # 3. E0.6-LR mode: four Q1 outcomes, Q2 outcomes, descriptive 3-point table
    # =========================================================================
    def lr_tsv(name, div_v, rep_v, rnd_v, base=35.31):
        return write_tsv(d / f"lr/{name}.tsv",
                         {"ft_un_div": div_v, "ft_un_rep": rep_v, "ft_un_random": rnd_v},
                         baseline=(("newstest2014", base),))

    lr1_ref = write_tsv(d / "lr/lr1.tsv", good, baseline=(("newstest2014", 35.31),))

    # Outcome 1: Q1 detected at 0.15
    rc, out = run_report(
        ctx, "--lr",
        "--lr015", lr_tsv("o1_015", t(35.00), t(34.20), t(35.00)),
        "--lr04", lr_tsv("o1_04", t(34.50), t(33.20), t(35.00)),
        "--lr1", lr1_ref,
    )
    ctx.check("E0.6-LR outcome 1 (Q1 detected at 0.15) + descriptive 3-point table",
              rc == 0 and "Q1 — DETECTED AT 0.15" in out
              and "not confined to an aggressive rate" in out
              and "Q2(0.15) — NOT DETECTED" in out
              and "Q2(0.4) — DETECTED" in out
              and "DESCRIPTIVE THREE-POINT TABLE" in out
              and "0.15" in out and "0.4" in out and "1.0*" in out
              and "35.00 ( -0.31)" in out and "+0.80" in out,
              f"rc={rc} {out[-1200:]}")

    # Outcome 2: Q1 detected at 0.4 but not at 0.15
    rc, out = run_report(
        ctx, "--lr",
        "--lr015", lr_tsv("o2_015", t(35.00), flat(35.00), t(35.00)),
        "--lr04", lr_tsv("o2_04", t(34.50), t(33.50), t(34.50)),
    )
    ctx.check("E0.6-LR outcome 2 (Q1 detected at 0.4 only, scope statement + 0.15 bound)",
              rc == 0 and "Q1 — DETECTED AT 0.4 BUT NOT AT 0.15" in out
              and "established down to lr_scale 0.4" in out
              and "scope statement" in out and "bound" in out,
              f"rc={rc} {out[-900:]}")

    # Outcome 3: Q1 detected at neither
    rc, out = run_report(
        ctx, "--lr",
        "--lr015", lr_tsv("o3_015", t(35.00), flat(35.00), flat(35.00)),
        "--lr04", lr_tsv("o3_04", t(34.50), flat(34.50), flat(34.50)),
    )
    ctx.check("E0.6-LR outcome 3 (Q1 detected at neither -> lr_scale 1.0 only, abstract)",
              rc == 0 and "Q1 — DETECTED AT NEITHER" in out
              and "stands for lr_scale 1.0 only" in out
              and "abstract says so" in out and "A null is never read as a finding" in out,
              f"rc={rc} {out[-900:]}")

    # All nine (Q1(0.15), Q1(0.4)) combinations: exactly one of the three registered branches
    q1_arm = {
        "POS": (t(35.00), t(34.00)),
        "NULL": (t(35.00), flat(35.00)),
        "NEG": (t(34.00), t(35.00)),
    }
    for s015 in ("POS", "NULL", "NEG"):
        for s04 in ("POS", "NULL", "NEG"):
            d15, r15 = q1_arm[s015]
            d04, r04 = q1_arm[s04]
            rc, out = run_report(
                ctx, "--lr",
                "--lr015", lr_tsv(f"grid_{s015}_{s04}_015", d15, r15, t(33.00)),
                "--lr04", lr_tsv(f"grid_{s015}_{s04}_04", d04, r04, t(34.50)),
            )
            q1_lines = [ln for ln in out.split("\n") if ln.startswith("Q1 — ")]
            q1_line = q1_lines[0] if len(q1_lines) == 1 else ""
            if s015 == "POS":
                ok_branch = (
                    "Q1 — DETECTED AT 0.15" in q1_line
                    and "not confined to an aggressive rate" in q1_line
                    and "DETECTED AT 0.4" not in q1_line
                    and "DETECTED AT NEITHER" not in q1_line
                )
                if s04 == "POS":
                    ok_side = "Q1(0.4): detected" in q1_line and "bound " not in q1_line and "direction alone" not in q1_line
                elif s04 == "NULL":
                    ok_side = "Q1(0.4): not detected" in q1_line and "bound " in q1_line
                else:
                    ok_side = "Q1(0.4): reversed" in q1_line and "reported by direction alone" in q1_line and "bound " not in q1_line
            elif s04 == "POS":
                ok_branch = (
                    "Q1 — DETECTED AT 0.4 BUT NOT AT 0.15" in q1_line
                    and "established down to lr_scale 0.4" in q1_line
                    and "scope statement" in q1_line
                    and "not confined" not in q1_line
                    and "DETECTED AT NEITHER" not in q1_line
                )
                if s015 == "NULL":
                    ok_side = "at 0.15 Q1 is not detected" in q1_line and "bound " in q1_line
                else:
                    ok_side = "at 0.15 Q1 is reversed" in q1_line and "reported by direction alone" in q1_line and "bound " not in q1_line
            else:
                ok_branch = (
                    "Q1 — DETECTED AT NEITHER" in q1_line
                    and "stands for lr_scale 1.0 only" in q1_line
                    and "abstract says so" in q1_line
                    and "not confined" not in q1_line
                    and "established down to" not in q1_line
                )
                p015_s = q1_line.split("Q1(0.4):")[0] if "Q1(0.4):" in q1_line else ""
                p04_s = q1_line.split("Q1(0.4):")[1] if "Q1(0.4):" in q1_line else ""
                ok_15 = (("Q1(0.15): not detected" in p015_s and "bound " in p015_s) if s015 == "NULL"
                         else ("Q1(0.15): reversed" in p015_s and "reported by direction alone" in p015_s and "bound " not in p015_s))
                ok_04 = (("not detected" in p04_s and "bound " in p04_s) if s04 == "NULL"
                         else ("reversed" in p04_s and "reported by direction alone" in p04_s and "bound " not in p04_s))
                ok_side = ok_15 and ok_04
            ctx.check(f"A1 E0.6-LR Q1 grid ({s015}, {s04}) selects exact registered branch",
                      rc == 0 and len(q1_lines) == 1 and ok_branch and ok_side
                      and "phase0/prereg_drafts.md, section E0.6-LR; phase0/e06_decisions.json" in out,
                      f"rc={rc} q1_lines={q1_lines}")

    # Q2(0.15) reversed and Q2(0.4) not detected wording sync
    rc, out = run_report(
        ctx, "--lr",
        "--lr015", lr_tsv("q2rev_015", t(34.00), t(35.00), t(33.00)),
        "--lr04", lr_tsv("q2rev_04", t(34.50), t(33.50), flat(34.50)),
    )
    ctx.check("E0.6-LR Q2 reversed and Q2 not-detected readings match registered text",
              rc == 0 and "Q2(0.15) — REVERSED" in out and "reported by direction alone" in out
              and "Q2(0.4) — NOT DETECTED" in out and "; no reading. A null is never read as a finding." in out
              and "scope check on learning rate, not a gate" in out,
              f"rc={rc} {out[-900:]}")

    # E0.6-LR fail-closed
    rc, out = run_report(ctx, "--lr", "--lr015", d / "lr/missing.tsv", "--lr04", d / "lr/o1_04.tsv")
    ctx.check("E0.6-LR missing file -> NO DECISION (exit 2)", rc == 2 and "NO DECISION" in out, f"rc={rc}")

    # =========================================================================
    # 4. Deliverable B: probe_run.sh LR parameter (unset == byte-identical to LR=1)
    #    and e03_run_matrix.py --lr-scales
    # =========================================================================
    pr = d / "probe_lr"
    fake_sft, fake_mt, fake_data, fakebin, shim = (
        pr / "sft", pr / "mt", pr / "data", pr / "bin", pr / "shim"
    )
    for p in (fake_sft / "phase0", fake_sft / "configs", fake_sft / "logs", fake_sft / "results",
              fake_mt / "src/training", fake_mt / "ckpt_hf", fake_data, fakebin, shim):
        p.mkdir(parents=True, exist_ok=True)
    for nm in ("ft_un_div", "ft_un_rep", "heldout_un"):
        for ext in ("en", "fr"):
            (fake_data / f"{nm}.{ext}").write_text("row\n", encoding="utf-8")
    (fake_data / "manifest.json").write_text(json.dumps({
        "written": [f"{nm}.{ext}" for nm in ("ft_un_div", "ft_un_rep", "heldout_un") for ext in ("en", "fr")]
                   + ["manifest.json"],
        "heldout_sets": {"heldout_un": {}},
    }), encoding="utf-8")
    (fake_mt / "src/training/trainer.py").write_text("# applied_target_tokens\n", encoding="utf-8")
    (fake_mt / "ckpt_hf/enfr_base_v1.1_averaged.pt").write_text("base\n", encoding="utf-8")
    (fake_sft / "configs/sft_base_enfr.yaml").write_text("{}\n", encoding="utf-8")

    (shim / "yaml.py").write_text(
        "import json\n"
        "def safe_load(f): return json.load(f)\n"
        "def safe_dump(o, f, **k): json.dump(o, f, indent=1)\n",
        encoding="utf-8",
    )
    faketorch = ctx.make_faketorch(pr)

    (fakebin / "nvidia-smi").write_text('#!/bin/sh\necho "GPU 0: Fake (UUID: a)"\n', encoding="utf-8")
    (fakebin / "nvidia-smi").chmod(0o755)
    (fakebin / "df").write_text(
        '#!/bin/sh\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\n'
        'echo "fake 600000000 0 600000000 0% /"\n',
        encoding="utf-8",
    )
    (fakebin / "df").chmod(0o755)

    # Stubs for the four scripts probe_run.sh invokes, recording exact argv to CALL_LOG
    (fake_sft / "phase0/e03_run_matrix.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['e03_run_matrix.py'] + sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('--out-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "lrs = args[args.index('--lr-scales') + 1].split(',') if '--lr-scales' in args else ['1', '0.5', '0.15', '0.05']\n"
        "(out / 'matrix.json').write_text(json.dumps({'controls_sha': 'deadbeef0000'}), encoding='utf-8')\n"
        "for lr in lrs:\n"
        "    (out / f'ft_un_div_lr{lr}.yaml').write_text(json.dumps({'checkpoint': {'dir': f'checkpoints/phase0/deadbeef0000/ft_un_div_lr{lr}'}}), encoding='utf-8')\n"
        "(out / 'run_stage2.sh').write_text(\n"
        "    '#!/usr/bin/env bash\\n'\n"
        "    f'python train.py --config {out}/ft_un_div_lr${{LR}}.yaml --resume ck --reset-optimizer --seed 42 --suffix _s42_st2\\n',\n"
        "    encoding='utf-8',\n"
        ")\n",
        encoding="utf-8",
    )
    (fake_sft / "phase0/warm_cache.py").write_text(
        "import json, os, sys\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['warm_cache.py'] + sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    (fake_sft / "phase0/run_parallel.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['run_parallel.py'] + sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "lr = args[args.index('--lr-scale') + 1]\n"
        "cwd = Path(args[args.index('--cwd') + 1])\n"
        "ck = cwd / f'checkpoints/phase0/deadbeef0000/ft_un_div_lr{lr}_s42_st2'\n"
        "ck.mkdir(parents=True, exist_ok=True)\n"
        "(ck / 'final.pt').write_text(json.dumps({'global_step': 115000}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (fake_sft / "phase0/e03_collect.py").write_text(
        "import json, os, sys\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['e03_collect.py'] + sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )

    def run_probe(probe_name, lr_val=None):
        shutil.rmtree(fake_mt / "checkpoints", ignore_errors=True)
        log = pr / f"calls_{probe_name}.jsonl"
        log.unlink(missing_ok=True)
        env = {
            "PATH": f"{fakebin}:/usr/bin:/bin:/usr/local/bin",
            "HOME": str(pr),
            "PYTHONPATH": f"{faketorch}{os.pathsep}{shim}",
            "SFT": str(fake_sft),
            "MT": str(fake_mt),
            "DATA": str(fake_data),
            "PY": ctx.PY,
            "PROBE": probe_name,
            "CONDITIONS": "ft_un_div,ft_un_rep",
            "SEEDS": "42,1,2",
            "GPUS": "1",
            "CALL_LOG": str(log),
        }
        if lr_val is not None:
            env["LR"] = lr_val
        r = subprocess.run(["bash", str(ctx.ROOT / "phase0/probe_run.sh")],
                           capture_output=True, text=True, timeout=120, env=env)
        calls = [json.loads(ln) for ln in log.read_text(encoding="utf-8").split("\n") if ln.strip()] if log.is_file() else []
        norm_out = re.sub(r">>> \S+", ">>> TS", r.stdout + r.stderr)
        return r.returncode, norm_out, calls

    rc_unset, out_unset, calls_unset = run_probe("p1", lr_val=None)
    rc_one, out_one, calls_one = run_probe("p1", lr_val="1")
    ctx.check("probe_run.sh with LR unset is byte-identical to LR=1 (stdout + every sub-command argv)",
              rc_unset == 0 and rc_one == 0 and calls_unset == calls_one and out_unset == out_one
              and len(calls_unset) == 4
              and "--lr-scales" not in calls_unset[0]
              and all(c[c.index("--lr-scale") + 1] == "1" for c in calls_unset[1:]),
              f"rc=({rc_unset},{rc_one}) calls_unset={calls_unset} calls_one={calls_one}")

    rc_015, out_015, calls_015 = run_probe("e06lr015", lr_val="0.15")
    ctx.check("probe_run.sh with LR=0.15 uses default matrix (no --lr-scales) and passes --lr-scale 0.15 everywhere",
              rc_015 == 0 and len(calls_015) == 4
              and "--lr-scales" not in calls_015[0]
              and all(c[c.index("--lr-scale") + 1] == "0.15" for c in calls_015[1:]),
              f"rc={rc_015} calls={calls_015} out={out_015[-300:]}")

    rc_04, out_04, calls_04 = run_probe("e06lr04", lr_val="0.4")
    ctx.check("probe_run.sh with LR=0.4 passes --lr-scales 0.4 to e03_run_matrix and --lr-scale 0.4 everywhere",
              rc_04 == 0 and len(calls_04) == 4
              and "--lr-scales" in calls_04[0] and calls_04[0][calls_04[0].index("--lr-scales") + 1] == "0.4"
              and all(c[c.index("--lr-scale") + 1] == "0.4" for c in calls_04[1:]),
              f"rc={rc_04} calls={calls_04} out={out_04[-300:]}")

    for bad_lr in ("0.40", "0", "-0.5", "abc"):
        rc_b, out_b, calls_b = run_probe("badlr", lr_val=bad_lr)
        ctx.check(f"probe_run.sh refuses bad LR={bad_lr!r} before touching anything",
                  rc_b != 0 and "bad LR" in out_b and not calls_b,
                  f"rc={rc_b} calls={calls_b} out={out_b[-200:]}")

    # Direct e03_run_matrix.py --lr-scales test (and default unchanged)
    mx = d / "matrix_lr"
    (mx / "data").mkdir(parents=True)
    for nm in ("ft_un_div", "ft_un_rep", "ft_un_random"):
        for ext in ("en", "fr"):
            (mx / "data" / f"{nm}.{ext}").write_text("line\n", encoding="utf-8")
    (mx / "base.yaml").write_text(json.dumps({
        "model": {"d_model": 512, "max_seq_len": 256},
        "training": {"batch_size": 24576, "accumulate_steps": 4, "max_steps": 115000, "lr_scale": 1.0,
                     "min_lr": 1e-5, "seed": 42, "eval_interval": 2000, "eval_interval_min": 1000},
        "data": {"train_src": "x.en", "train_tgt": "x.fr", "valid_src": "v.en"},
        "checkpoint": {"dir": "ck", "keep_last": 5}, "logging": {},
    }), encoding="utf-8")
    base_args = [ctx.ROOT / "phase0/e03_run_matrix.py", "--base-config", mx / "base.yaml",
                 "--data-dir", mx / "data", "--no-controls-fingerprint",
                 "--conditions", "ft_un_div,ft_un_rep,ft_un_random", "--seeds", "42,1,2,3,4"]
    rc_def, o_def = ctx.run(base_args + ["--out-dir", mx / "out_def"], env={"PYTHONPATH": str(shim)})
    r_def = (mx / "out_def/run_stage2.sh").read_text(encoding="utf-8") if rc_def == 0 else ""
    ctx.check("e03_run_matrix without --lr-scales keeps the default 4 rates (12 configs, VALID unchanged)",
              rc_def == 0 and len(list((mx / "out_def").glob("ft_*.yaml"))) == 12
              and 'VALID="1 0.5 0.15 0.05"' in r_def, f"rc={rc_def} {o_def[-200:]}")

    rc_04m, o_04m = ctx.run(base_args + ["--out-dir", mx / "out_04", "--lr-scales", "0.4"],
                            env={"PYTHONPATH": str(shim)})
    r_04m = (mx / "out_04/run_stage2.sh").read_text(encoding="utf-8") if rc_04m == 0 else ""
    cfg_04 = json.loads((mx / "out_04/ft_un_div_lr0.4.yaml").read_text(encoding="utf-8")) if rc_04m == 0 else {}
    want_peak = 0.4 * (512 ** -0.5) * ((105_000 // 4) ** -0.5)
    ctx.check("e03_run_matrix --lr-scales 0.4 builds 3 configs with lr_scale=0.4, exact min_lr, and VALID=\"0.4\"",
              rc_04m == 0 and len(list((mx / "out_04").glob("ft_*.yaml"))) == 3
              and 'VALID="0.4"' in r_04m
              and cfg_04.get("training", {}).get("lr_scale") == 0.4
              and abs(cfg_04.get("training", {}).get("min_lr", 0.0) - want_peak) < 1e-12,
              f"rc={rc_04m} cfg={cfg_04.get('training')} {o_04m[-200:]}")

    for bad_sc in ("0", "-0.4", "abc", "0.4,0.40"):
        rc_bs, o_bs = ctx.run(base_args + ["--out-dir", mx / "out_bad", "--lr-scales", bad_sc],
                              env={"PYTHONPATH": str(shim)})
        ctx.check(f"e03_run_matrix --lr-scales {bad_sc!r} is refused",
                  rc_bs != 0 and "--lr-scales" in o_bs, f"rc={rc_bs} {o_bs[-200:]}")

    # Wrapper fail-closed checks on an empty DATA dir (never modifies DATA, leaves console log)
    scratch = d / "wrap_sft"
    empty = d / "wrap_empty"
    scratch.mkdir()
    empty.mkdir()
    env0 = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(d),
            "DATA": str(empty), "SFT": str(scratch), "PY": ctx.PY}
    q6 = subprocess.run(["bash", str(ctx.ROOT / "phase0/e06_run.sh")],
                        capture_output=True, text=True, timeout=120, env=env0)
    ctx.check("e06_run.sh refuses an unbuilt DATA dir without SRC and writes console log",
              q6.returncode != 0 and "NOT BUILT" in q6.stdout and "SRC" in q6.stdout + q6.stderr
              and (scratch / "logs/e06_console.log").is_file(), (q6.stdout + q6.stderr)[-400:])

    qlr = subprocess.run(["bash", str(ctx.ROOT / "phase0/e06_lr_run.sh")],
                         capture_output=True, text=True, timeout=120, env=env0)
    ctx.check("e06_lr_run.sh refuses an unbuilt DATA dir (read-only reuse) and writes console log",
              qlr.returncode != 0 and "REFUSED" in qlr.stdout + qlr.stderr
              and (scratch / "logs/e06_lr_console.log").is_file(), (qlr.stdout + qlr.stderr)[-400:])

    # =========================================================================
    # 5. A2 & A8: updated registered wordings, N+ with S-, ungated V, headers
    # =========================================================================
    rc, out = run_report(ctx, "--results", d / "r/good_disk.tsv")
    ctx.check("A2/A8 E0.6 header, N+ French recurrence & matching, C1 subword residuals, and V beside C1",
              rc == 0
              and "PRE-STATED OUTCOMES (phase0/prereg_drafts.md, section E0.6; phase0/e06_decisions.json):" in out
              and "prereg_e06_draft.md" not in out and "decisions_brief.md" not in out
              and "the caps and the nearest-neighbour rarest-word matching change" in out
              and "its French recurs somewhat more than R0's (N1: 4-gram recurrence 0.3744 against 0.3538)" in out
              and "not measured" not in out
              and out.count("what else the caps and that matching change, are not tested.") == 2
              and "Subword coverage is not held fixed: div_narrow has 3.2% more source and 2.4% more target piece types than ft_un_rep (Decision 1)" in out
              and "The repetitive side without its duplicate sources" in out
              and "25,256 against 33,098 source types" in out
              and "Subword coverage is not held fixed (div_narrow_dd has 2.9% more source and 2.3% more target piece types than rep_dedup; Decision 1)" in out
              and "gated by neither bridge" in out
              and "C1-beyond-coverage is reported beside it: YES" in out,
              f"rc={rc} {out[-1800:]}")

    rc, out = run_report(ctx, "--results", d / "r/n0_splus.tsv")
    ctx.check("A2 S+ lists all unmatched properties (French word types, N1, exposure, subword coverage)",
              rc == 0
              and "beyond source and French word-type counts" in out
              and "source short-n-gram recurrence (N1)" in out
              and "pretraining exposure (38.3% against 36.8% of sources)" in out
              and "subword coverage (A_narrow has 4.5% more source and 9.7% more target piece types than ft_un_div)" in out,
              f"rc={rc} {out[-1000:]}")

    rc, out = run_report(ctx, "--results", d / "r/ho_det.tsv")
    ctx.check("A2 heldout_un reading includes subword coverage alongside in-domain coverage and genre/style",
              rc == 0 and "Subword coverage, in-domain coverage and genre or style all remain open." in out,
              f"rc={rc} {out[-1500:]}")

    # A2: N+ with S- while observed P sits inside N's 95% Welch CI -> must be "not at the full gap"
    # and Joint must emit the reversed-contrast line (S is not S0).
    nplus_sminus = {
        **good,
        "R0": wide(35.00), "A_narrow": flat(34.00), "ft_un_div": flat(34.20), "ft_un_random": t(35.20),
    }
    rc, out = run_report(ctx, "--results", write_tsv(d / "r/nplus_sminus.tsv", nplus_sminus))
    ctx.check("A2 N+ with S- (even when P lies inside N's 95% CI) -> N+ not at full gap & reversed Joint line",
              rc == 0
              and "P — HOLDS" in out and "Q2' — REPLICATES E0.5" in out
              and "N — N+ not at the full gap" in out
              and "S — S- (reversed)" in out
              and "JOINT (N, S) — no joint reading offered (N+, S-)" in out
              and "consistent with the whole gap P" not in out,
              f"rc={rc} {out[-1200:]}")

    # A2: V DETECTED reports C1-beyond-coverage beside it by its own outcome (NOT DETECTED with bound; REVERSED by direction alone)
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/v_c1_null.tsv", {**good, "div_narrow": t(32.50), "ft_un_rep": flat(32.50)},
    ))
    v_ln = next((ln for ln in out.split("\n") if ln.startswith("V — ")), "")
    ctx.check("A2 V DETECTED reports C1-beyond-coverage NOT DETECTED with its bound beside it",
              rc == 0 and "Q1' — REPLICATES E0.5" in out
              and "V — DETECTED" in v_ln
              and "C1-beyond-coverage is reported beside it: NOT DETECTED" in v_ln
              and "bound " in v_ln,
              f"rc={rc} v_ln={v_ln}")

    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/v_c1_rev.tsv", {**good, "div_narrow": t(31.50), "ft_un_rep": t(32.50)},
    ))
    v_ln = next((ln for ln in out.split("\n") if ln.startswith("V — ")), "")
    ctx.check("A2 V DETECTED reports C1-beyond-coverage REVERSED by direction alone (no bound)",
              rc == 0 and "Q1' — REPLICATES E0.5" in out
              and "V — DETECTED" in v_ln
              and "C1-beyond-coverage is reported beside it: REVERSED" in v_ln
              and "reported by direction alone" in v_ln and "bound " not in v_ln,
              f"rc={rc} v_ln={v_ln}")

    # =========================================================================
    # 6. A3: validate_tsv() extra conditions, allow_sets, baseline rows, secondary test sets
    # =========================================================================
    rc, out = run_report(ctx, "--results", write_tsv(d / "a3/extra_e06.tsv", {**good, "ft_topk_div": t(33.0)}))
    ctx.check("A3 extra condition outside allowed sets in E0.6 -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "ft_topk_div" in out, f"rc={rc} {out[-300:]}")

    rc, out = run_report(ctx, "--lr", "--lr015", d / "r/good_disk.tsv", "--lr04", d / "lr/o1_04.tsv")
    ctx.check("A3 9-set E0.6 TSV passed as --lr015 is refused (outside UN_TRIPLE)",
              rc == 2 and "NO DECISION" in out and "unexpected condition" in out, f"rc={rc} {out[-300:]}")

    lr1_bad = write_tsv(d / "a3/lr1_e05.tsv", {**good, "ft_topk_div": t(33.0)})
    rc, out = run_report(ctx, "--lr", "--lr015", d / "lr/o1_015.tsv", "--lr04", d / "lr/o1_04.tsv", "--lr1", lr1_bad)
    ctx.check("A3 --lr1 accepts E0.6's 9 sets (allow_sets=SETS) but refuses conditions outside SETS",
              rc == 2 and "NO DECISION" in out and "ft_topk_div" in out, f"rc={rc} {out[-300:]}")

    dup_base_news = write_tsv(d / "a3/dup_base_news.tsv", good)
    with open(dup_base_news, "a", encoding="utf-8") as f:
        f.write("baseline\t0\tnewstest2014\t35.32\n")
    rc, out = run_report(ctx, "--results", dup_base_news)
    ctx.check("A3 baseline with 2 rows on newstest2014 -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "baseline" in out, f"rc={rc} {out[-300:]}")

    dup_base_ho = write_tsv(d / "a3/dup_base_ho.tsv", good)
    with open(dup_base_ho, "a", encoding="utf-8") as f:
        f.write("baseline\t0\theldout_un\t46.84\n")
    rc, out = run_report(ctx, "--results", dup_base_ho)
    ctx.check("A3 baseline with 2 rows on heldout_un -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "baseline" in out and "heldout_un" in out, f"rc={rc} {out[-300:]}")

    ho_miss = {k: t(45.0) for k in good if k != "R0"}
    rc, out = run_report(ctx, "--results", write_tsv(d / "a3/ho_miss.tsv", good, extra_ts={"heldout_un": ho_miss}))
    ctx.check("A3 secondary test set missing a needed set -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "heldout_un" in out and "R0" in out, f"rc={rc} {out[-300:]}")

    ho_short = {k: t(45.0) for k in good}
    ho_short["A_narrow"] = t(45.0)[:3]
    rc, out = run_report(ctx, "--results", write_tsv(d / "a3/ho_short.tsv", good, extra_ts={"heldout_un": ho_short}))
    ctx.check("A3 secondary test set with 3 of 5 seeds on one set -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "heldout_un" in out and "3 of 5" in out, f"rc={rc} {out[-300:]}")

    # =========================================================================
    # 7. A4, A6, A7: rate-pinned logs, wrong log/count refusal, token tags, late_slope dedup
    # =========================================================================
    # Shared logdir with both lr0.15 (flat dev slope) and lr0.4 (steep dev slope):
    # proves A4 (rate-pinned find_logs) and A6 (label inside [QUALIFIED (Q1(0.4)): ...]).
    a4_dir = d / "a4_shared"
    lr015_p = lr_tsv("a4_015", t(35.00), t(34.00), t(35.00))
    lr04_p = lr_tsv("a4_04", t(34.50), t(33.50), t(34.50))
    lr_tok = {"ft_un_div": 70_000_000, "ft_un_rep": 68_400_000, "ft_un_random": 70_000_000}
    lr015_p.with_suffix(".meta.json").write_text(json.dumps({
        "lr_scale": "0.15",
        "budget": {f"{c} {sd}": {"applied_target_tokens": v} for c, v in lr_tok.items() for sd in (42, 1, 2, 3, 4)},
    }), encoding="utf-8")
    lr04_p.with_suffix(".meta.json").write_text(json.dumps({
        "lr_scale": "0.4",
        "budget": {f"{c} {sd}": {"applied_target_tokens": v} for c, v in lr_tok.items() for sd in (42, 1, 2, 3, 4)},
    }), encoding="utf-8")
    shared_ld = a4_dir / "logs"
    shared_ld.mkdir(parents=True, exist_ok=True)
    for cnd, v in lr_tok.items():
        for sd in (42, 1, 2, 3, 4):
            tr_flat = "".join(f"Step {106000 + 1000 * k} | Valid BLEU: {31.0 - 0.01 * k:.2f}\n" for k in range(10))
            tr_steep = "".join(f"Step {106000 + 1000 * k} | Valid BLEU: {31.0 - 1.0 * k:.2f}\n" for k in range(10))
            (shared_ld / f"{cnd}_lr0.15_s{sd}_st2.log").write_text(
                tr_flat + f"Step 115000 | Tok(applied) {v / 1e9:.4f}B\n", encoding="utf-8"
            )
            (shared_ld / f"{cnd}_lr0.4_s{sd}_st2.log").write_text(
                tr_steep + f"Step 115000 | Tok(applied) {v / 1e9:.4f}B\n", encoding="utf-8"
            )
    rc, out = run_report(ctx, "--lr", "--lr015", lr015_p, "--lr04", lr04_p,
                         "--logdir015", shared_ld, "--logdir04", shared_ld)
    q1_ln = next((ln for ln in out.split("\n") if ln.startswith("Q1 — ")), "")
    ctx.check("A4/A6 shared logdir pins lr tag (0.15 flat immaterial, 0.4 steep QUALIFIED with rate label)",
              rc == 0
              and "[QUALIFIED (Q1(0.4)):" in q1_ln
              and "[QUALIFIED (Q1(0.15)):" not in q1_ln,
              f"rc={rc} q1_ln={q1_ln}")

    # A4: wrong log count for a set (3 of 5, and 6 of 5) -> NO DECISION (exit 2) naming set & counts
    ld_short = d / "a4_short_logs"
    ld_short.mkdir(parents=True, exist_ok=True)
    for sd in (42, 1, 2):
        (ld_short / f"ft_un_r0_lr1_s{sd}_st2.log").write_text(
            "".join(f"Step {106000 + 1000 * k} | Valid BLEU: {31.0 - 0.1 * k:.2f}\n" for k in range(10)),
            encoding="utf-8",
        )
    rc, out = run_report(ctx, "--results", d / "r/good_disk.tsv", "--logdir", ld_short)
    ctx.check("A4 3 logs for R0 when expect_seeds=5 -> NO DECISION naming R0, 3, and 5",
              rc == 2 and "NO DECISION" in out and "R0" in out and "3" in out and "5" in out,
              f"rc={rc} {out[-400:]}")

    for sd in (3, 4, 99):
        (ld_short / f"ft_un_r0_lr1_s{sd}_st2.log").write_text(
            "".join(f"Step {106000 + 1000 * k} | Valid BLEU: {31.0 - 0.1 * k:.2f}\n" for k in range(10)),
            encoding="utf-8",
        )
    rc, out = run_report(ctx, "--results", d / "r/good_disk.tsv", "--logdir", ld_short)
    ctx.check("A4 6 logs for R0 when expect_seeds=5 -> NO DECISION naming R0, 6, and 5",
              rc == 2 and "NO DECISION" in out and "R0" in out and "6" in out and "5" in out,
              f"rc={rc} {out[-400:]}")

    # A4: wrong exact count in .meta.json (3 of 5 for R0) -> NO DECISION (exit 2)
    p_badmeta = write_tsv(d / "a4_badmeta/e06.tsv", good)
    bad_budget = {f"{c} {sd}": {"applied_target_tokens": v}
                  for c, v in exact_tok.items()
                  for sd in ((42, 1, 2) if c == "ft_un_r0" else (42, 1, 2, 3, 4))}
    p_badmeta.with_suffix(".meta.json").write_text(json.dumps({"budget": bad_budget}), encoding="utf-8")
    rc, out = run_report(ctx, "--results", p_badmeta)
    ctx.check("A4 3 exact counts for R0 in .meta.json when expect_seeds=5 -> NO DECISION naming R0, 3, 5",
              rc == 2 and "NO DECISION" in out and "R0" in out and "3" in out and "5" in out,
              f"rc={rc} {out[-400:]}")

    # A6: bracketed tags always carry contrast label; imb <= 2% without dev trace still returns "not bounded";
    # imb == 0 without dev trace returns no tag.
    rc, out = run_report(ctx, "--results", d / "r/good_disk.tsv")
    ctx.check("A6 missing counts tag carries contrast label",
              rc == 0 and "[tokens applied (Q1') not reported]" in out
              and "[tokens applied (N) not reported]" in out,
              f"rc={rc} {out[-800:]}")

    p_small_imb = write_tsv(d / "a6_small/e06.tsv", good)
    small_tok = {**exact_tok, "ft_un_div": 70_000_000, "ft_un_div_narrow": 69_500_000, "ft_un_r0": 70_000_000,
                 "ft_un_a_narrow": 70_000_000}
    p_small_imb.with_suffix(".meta.json").write_text(json.dumps({
        "budget": {f"{c} {sd}": {"applied_target_tokens": v}
                   for c, v in small_tok.items() for sd in (42, 1, 2, 3, 4)},
    }), encoding="utf-8")
    rc, out = run_report(ctx, "--results", p_small_imb)
    v_ln = next((ln for ln in out.split("\n") if ln.startswith("V — ")), "")
    n_ln = next((ln for ln in out.split("\n") if ln.startswith("N — ")), "")
    ctx.check("A6 small imbalance (<=2%) without dev trace emits labeled not-bounded tag; zero imbalance emits none",
              rc == 0
              and "[token imbalance (V) not bounded]" in v_ln
              and "[token imbalance (N) not bounded]" not in n_ln,
              f"rc={rc} v_ln={v_ln} n_ln={n_ln}")

    # A7: late_slope() deduplicates repeated steps keeping the last value in the file
    ld_dup = d / "a7_dup_logs"
    ld_dup.mkdir(parents=True, exist_ok=True)
    dup_trace = (
        "Step 106,000 | Valid BLEU: 20.00\n"
        "Step 106,000 | Valid BLEU: 30.00\n"
        "Step 107,000 | Valid BLEU: 29.00\n"
        "Step 108,000 | Valid BLEU: 28.00\n"
        "Step 109,000 | Valid BLEU: 27.00\n"
        "Step 110,000 | Valid BLEU: 10.00\n"
        "Step 110,000 | Valid BLEU: 26.00\n"
        "Step 111,000 | Valid BLEU: 25.00\n"
        "Step 112,000 | Valid BLEU: 24.00\n"
        "Step 113,000 | Valid BLEU: 23.00\n"
        "Step 114,000 | Valid BLEU: 22.00\n"
        "Step 115,000 | Valid BLEU: 21.00\n"
    )
    for sd in (42, 1, 2, 3, 4):
        (ld_dup / f"ft_un_div_lr1_s{sd}_st2.log").write_text(dup_trace, encoding="utf-8")
    got_ls = e06.late_slope(ld_dup, "ft_un_div", lr_tag="1", expect_seeds=5)
    ctx.check("A7 late_slope() keeps last value per step (matching dev_bleu_curves)",
              got_ls is not None and abs(got_ls[0] - (-0.001)) < 1e-12 and abs(got_ls[1] - 10000.0) < 1e-12,
              f"got={got_ls}")

    # =========================================================================
    # 8. A5: meta.json lr_scale, same-file --lr015/--lr04, seed ids and --seeds
    # =========================================================================
    p_lr_bad = write_tsv(d / "a5/e06_badlr.tsv", good)
    p_lr_bad.with_suffix(".meta.json").write_text(json.dumps({"lr_scale": "0.15"}), encoding="utf-8")
    rc, out = run_report(ctx, "--results", p_lr_bad)
    ctx.check("A5 E0.6 refuses .meta.json with wrong lr_scale (0.15 != 1)",
              rc == 2 and "NO DECISION" in out and "lr_scale" in out, f"rc={rc} {out[-300:]}")

    p_lr_num = write_tsv(d / "a5/e06_numlr.tsv", good)
    p_lr_num.with_suffix(".meta.json").write_text(json.dumps({"lr_scale": "1.0"}), encoding="utf-8")
    rc, out = run_report(ctx, "--results", p_lr_num)
    ctx.check("A5 E0.6 accepts .meta.json lr_scale='1.0' by numeric comparison against 1",
              rc == 0, f"rc={rc} {out[-300:]}")

    p_015_wrong = lr_tsv("a5_015_wrong", t(35.00), t(34.00), t(35.00))
    p_015_wrong.with_suffix(".meta.json").write_text(json.dumps({"lr_scale": "0.4"}), encoding="utf-8")
    p_04_ok = lr_tsv("a5_04_ok", t(34.50), t(33.50), t(34.50))
    p_04_ok.with_suffix(".meta.json").write_text(json.dumps({"lr_scale": 0.4}), encoding="utf-8")
    rc, out = run_report(ctx, "--lr", "--lr015", p_015_wrong, "--lr04", p_04_ok)
    ctx.check("A5 --lr015 refuses .meta.json with lr_scale='0.4'",
              rc == 2 and "NO DECISION" in out and "lr_scale" in out, f"rc={rc} {out[-300:]}")

    rc, out = run_report(ctx, "--lr", "--lr015", p_04_ok, "--lr04", p_04_ok)
    ctx.check("A5 refuses when --lr015 and --lr04 are the same file",
              rc == 2 and "NO DECISION" in out and "same file" in out, f"rc={rc} {out[-300:]}")

    p_lr1_wrong = write_tsv(d / "a5/lr1_wrong.tsv", good)
    p_lr1_wrong.with_suffix(".meta.json").write_text(json.dumps({"lr_scale": "0.4"}), encoding="utf-8")
    rc, out = run_report(ctx, "--lr", "--lr015", d / "lr/o1_015.tsv", "--lr04", d / "lr/o1_04.tsv",
                         "--lr1", p_lr1_wrong)
    ctx.check("A5 --lr1 refuses .meta.json with wrong lr_scale (0.4 != 1)",
              rc == 2 and "NO DECISION" in out and "lr_scale" in out, f"rc={rc} {out[-300:]}")

    p_custom_seeds = write_tsv(d / "a5/custom_seeds.tsv", good, seeds=(10, 11, 12, 13, 14))
    rc, out = run_report(ctx, "--results", p_custom_seeds)
    ctx.check("A5 default expect_seeds=5 refuses seed ids other than 42,1,2,3,4",
              rc == 2 and "NO DECISION" in out and "seed" in out, f"rc={rc} {out[-300:]}")

    rc, out = run_report(ctx, "--results", p_custom_seeds, "--seeds", "10,11,12,13,14")
    ctx.check("A5 --seeds 10,11,12,13,14 accepts matching custom seed ids",
              rc == 0, f"rc={rc} {out[-300:]}")

    p_3seed_mismatch = write_tsv(d / "a5/three_mismatch.tsv", {k: v[:3] for k, v in good.items()}, seeds=(42, 1, 2))
    txt_mm = p_3seed_mismatch.read_text(encoding="utf-8").replace("ft_un_r0\t2\t", "ft_un_r0\t9\t", 1)
    p_3seed_mismatch.write_text(txt_mm, encoding="utf-8")
    rc, out = run_report(ctx, "--results", p_3seed_mismatch, "--expect-seeds", "3")
    ctx.check("A5 mismatched seed ids across sets refused even with non-default --expect-seeds 3",
              rc == 2 and "NO DECISION" in out and "seed" in out, f"rc={rc} {out[-300:]}")

    p_3seed_ok = write_tsv(d / "a5/three_ok.tsv", {k: v[:3] for k, v in good.items()}, seeds=(42, 1, 2))
    rc, out = run_report(ctx, "--results", p_3seed_ok, "--expect-seeds", "3")
    ctx.check("A5 matching seed ids across all sets accepted with --expect-seeds 3",
              rc == 0, f"rc={rc} {out[-300:]}")

    rc, out = run_report(ctx, "--results", p_3seed_ok, "--seeds", "42,1,2")
    ctx.check("A5 --seeds count disagreeing with --expect-seeds -> NO DECISION (exit 2)",
              rc == 2 and "NO DECISION" in out and "--seeds" in out, f"rc={rc} {out[-300:]}")

    # =========================================================================
    # 9. Shell wrappers A9-A14 (e06_run.sh and e06_lr_run.sh in temporary tree)
    # =========================================================================
    sh_t = d / "shell_wrappers"
    wsft, wmt, wdata, wbin, wflores = (
        sh_t / "sft", sh_t / "mt", sh_t / "data_override", sh_t / "bin", sh_t / "flores"
    )
    for p in (wsft / "phase0/next/e06_dryrun_20261205", wsft / "configs", wsft / "logs", wsft / "results",
              wmt / "checkpoints", wdata, wbin, wflores):
        p.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ctx.ROOT / "phase0/e06_run.sh", wsft / "phase0/e06_run.sh")
    shutil.copy2(ctx.ROOT / "phase0/e06_lr_run.sh", wsft / "phase0/e06_lr_run.sh")
    (wsft / "phase0/e06_decisions.json").write_text('{"test": true}\n', encoding="utf-8")
    dry_man_path = wsft / "phase0/next/e06_dryrun_20261205/dry_run_manifest.json"
    dry_man_doc = {
        "written": ["ft_un_div.en", "ft_un_div.fr", "NOT_FOR_TRAINING", "dry_run_manifest.json"],
        "sha256": {"ft_un_div.en": "aaaa", "ft_un_div.fr": "bbbb", "NOT_FOR_TRAINING": "cccc"},
    }
    dry_man_path.write_text(json.dumps(dry_man_doc) + "\n", encoding="utf-8")
    data_man_doc = {
        "written": ["ft_un_div.en", "ft_un_div.fr", "manifest.json"],
        "sha256": {"ft_un_div.en": "aaaa", "ft_un_div.fr": "bbbb"},
    }
    (wdata / "ft_un_div.en").write_text("hello world\n", encoding="utf-8")
    (wdata / "ft_un_div.fr").write_text("bonjour monde\n", encoding="utf-8")
    (wdata / "manifest.json").write_text(json.dumps(data_man_doc) + "\n", encoding="utf-8")
    (wflores / "devtest.en").write_text("src line\n", encoding="utf-8")
    (wflores / "devtest.fr").write_text("ref line\n", encoding="utf-8")
    (wflores / "eng_Latn.jsonl").write_text('{"id": 0, "text": "src"}\n', encoding="utf-8")
    (wflores / "fra_Latn.jsonl").write_text('{"id": 0, "text": "ref"}\n', encoding="utf-8")

    (wbin / "nvidia-smi").write_text('#!/bin/sh\necho "0, Fake GPU, 32000 MiB, 550.0"\n', encoding="utf-8")
    (wbin / "nvidia-smi").chmod(0o755)
    (wbin / "df").write_text(
        '#!/bin/sh\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\n'
        'echo "fake 600000000 0 ${FAKE_DF_KB:-600000000} 0% /"\n',
        encoding="utf-8",
    )
    (wbin / "df").chmod(0o755)

    (wsft / "phase0/e06_build.py").write_text(
        "import json, os, sys\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['e06_build.py'] + sys.argv[1:]) + '\\n')\n"
        "raise SystemExit(int(os.environ.get('STUB_VERIFY_RC', '0')))\n",
        encoding="utf-8",
    )
    (wsft / "phase0/probe_run.sh").write_text(
        "#!/bin/bash\n"
        "\"$PY\" -c 'import json, os, sys; open(os.environ[\"CALL_LOG\"], \"a\", encoding=\"utf-8\").write(json.dumps(sys.argv[1:]) + \"\\n\")' "
        "probe_run.sh \"$PROBE\" \"${LR:-1}\"\n"
        "if [ \"${STUB_PROBE_FAIL:-}\" = \"ALL\" ] || [ \"${STUB_PROBE_FAIL:-}\" = \"$PROBE\" ]; then\n"
        "  exit 1\n"
        "fi\n"
        "mkdir -p \"$SFT/configs/phase0_${PROBE}\" \"$SFT/results\"\n"
        "echo '#!/bin/bash' > \"$SFT/configs/phase0_${PROBE}/run_stage2.sh\"\n"
        "printf 'stub\\n' > \"$SFT/results/${PROBE}_probe.tsv\"\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (wsft / "phase0/probe_run.sh").chmod(0o755)
    (wsft / "phase0/e06_decode.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['e06_decode.py'] + sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('--out') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'outputs_manifest.json').write_text('{\"complete\": true}\\n', encoding='utf-8')\n"
        "raise SystemExit(int(os.environ.get('STUB_DECODE_RC', '0')))\n",
        encoding="utf-8",
    )
    (wsft / "phase0/e06_secondary.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['e06_secondary.py'] + sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('--out') + 1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('{\"deciding\": false}\\n', encoding='utf-8')\n"
        "print('secondary ok')\n"
        "raise SystemExit(int(os.environ.get('STUB_SEC_RC', '0')))\n",
        encoding="utf-8",
    )
    (wsft / "phase0/e06_report.py").write_text(
        "import json, os, sys\n"
        "open(os.environ['CALL_LOG'], 'a', encoding='utf-8').write(json.dumps(['e06_report.py'] + sys.argv[1:]) + '\\n')\n"
        "print('report ok')\n"
        "raise SystemExit(int(os.environ.get('STUB_REPORT_RC', '0')))\n",
        encoding="utf-8",
    )

    def run_wrapper(script_name, extra_env=None, clean=True):
        if clean:
            for sub in ("results", "configs", "logs"):
                shutil.rmtree(wsft / sub, ignore_errors=True)
                (wsft / sub).mkdir(parents=True, exist_ok=True)
            shutil.rmtree(wmt / "checkpoints", ignore_errors=True)
            (wmt / "checkpoints").mkdir(parents=True, exist_ok=True)
        clog = sh_t / f"calls_{script_name}.jsonl"
        clog.unlink(missing_ok=True)
        env = {
            "PATH": f"{wbin}:/usr/bin:/bin:/usr/local/bin",
            "HOME": str(sh_t),
            "SFT": str(wsft),
            "MT": str(wmt),
            "DATA": str(wdata),
            "PY": ctx.PY,
            "CALL_LOG": str(clog),
        }
        if extra_env:
            env.update(extra_env)
        r = subprocess.run(["bash", str(wsft / "phase0" / script_name)],
                           capture_output=True, text=True, timeout=120, env=env)
        calls = ([json.loads(ln) for ln in clog.read_text(encoding="utf-8").split("\n") if ln.strip()]
                 if clog.is_file() else [])
        return r.returncode, r.stdout + r.stderr, calls

    # A9(a): wrong DECISIONS sha256 refused in e06_run.sh
    rc, out, calls = run_wrapper("e06_run.sh", {"FLORES_DIR": str(wflores)})
    ctx.check("A9(a) e06_run.sh refuses wrong DECISIONS sha256 before build or training",
              rc != 0 and "REFUSED" in out and "DECISIONS" in out and not calls,
              f"rc={rc} calls={calls} out={out[-400:]}")

    # A9(a): wrong DRY_RUN_MANIFEST sha256 refused in e06_lr_run.sh
    rc, out, calls = run_wrapper("e06_lr_run.sh", {"FLORES_DIR": str(wflores)})
    ctx.check("A9(a) e06_lr_run.sh refuses wrong DRY_RUN_MANIFEST sha256 before training",
              rc != 0 and "REFUSED" in out and "DRY_RUN_MANIFEST" in out
              and not any(c[0] == "probe_run.sh" for c in calls),
              f"rc={rc} calls={calls} out={out[-400:]}")

    # A9(a) + A13 + A14: ALLOW_UNPINNED=1 accepted, echoed loudly into e06_box.txt, runs secondary,
    # packs overridden DATA & secondary files, and prints final checklist.
    rc, out, calls = run_wrapper("e06_run.sh", {"ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores)})
    box_txt = (wsft / "results/e06_box.txt").read_text(encoding="utf-8") if (wsft / "results/e06_box.txt").is_file() else ""
    art_names = []
    if (wsft / "results/e06_artifacts.tar.gz").is_file():
        with tarfile.open(wsft / "results/e06_artifacts.tar.gz", "r:gz") as tf:
            art_names = tf.getnames()
    ctx.check("A9/A13/A14 e06_run.sh ALLOW_UNPINNED=1 logs to e06_box.txt, runs secondary, packs overridden DATA, prints checklist",
              rc == 0 and "ALLOW_UNPINNED=1" in box_txt
              and any(c[0] == "e06_decode.py" and "--flores-src" in c for c in calls)
              and any(c[0] == "e06_secondary.py" for c in calls)
              and any(c[0] == "e06_report.py" for c in calls)
              and any(n.endswith("data_override/manifest.json") for n in art_names)
              and any(n.endswith("results/e06_secondary.json") for n in art_names)
              and any(n.endswith("results/e06_secondary.txt") for n in art_names)
              and any("e06_outputs" in n for n in art_names)
              and "phase0/e06_metrics_run.sh" in out,
              f"rc={rc} calls={calls} art={art_names[:15]} out={out[-500:]}")

    # A9(c): $DATA/manifest.json sha256 mismatch against dry_run_manifest refused in BOTH run scripts
    (wdata / "manifest.json").write_text(json.dumps({
        "written": ["ft_un_div.en", "ft_un_div.fr", "manifest.json"],
        "sha256": {"ft_un_div.en": "dead", "ft_un_div.fr": "bbbb"},
    }) + "\n", encoding="utf-8")
    rc, out, calls = run_wrapper("e06_run.sh", {"ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores)})
    ctx.check("A9(c) e06_run.sh refuses pre-verified DATA whose manifest.json disagrees with dry_run_manifest",
              rc != 0 and "REFUSED" in out and "ft_un_div.en" in out
              and not any(c[0] == "probe_run.sh" for c in calls),
              f"rc={rc} calls={calls} out={out[-400:]}")
    rc, out, calls = run_wrapper("e06_lr_run.sh", {"ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores)})
    ctx.check("A9(c) e06_lr_run.sh refuses DATA whose manifest.json disagrees with dry_run_manifest",
              rc != 0 and "REFUSED" in out and "ft_un_div.en" in out
              and not any(c[0] == "probe_run.sh" for c in calls),
              f"rc={rc} calls={calls} out={out[-400:]}")
    (wdata / "manifest.json").write_text(json.dumps(data_man_doc) + "\n", encoding="utf-8")

    # A12: missing FLORES refused; .jsonl refused; ALLOW_NO_FLORES=1 accepted with warning in BOTH scripts
    for scr in ("e06_run.sh", "e06_lr_run.sh"):
        rc, out, calls = run_wrapper(scr, {"ALLOW_UNPINNED": "1"})
        ctx.check(f"A12 {scr} refuses missing FLORES+ devtest before training",
                  rc != 0 and "REFUSED" in out and "FLORES" in out
                  and not any(c[0] == "probe_run.sh" for c in calls),
                  f"rc={rc} calls={calls} out={out[-400:]}")
        rc, out, calls = run_wrapper(scr, {
            "ALLOW_UNPINNED": "1",
            "FLORES_SRC": str(wflores / "eng_Latn.jsonl"),
            "FLORES_REF": str(wflores / "fra_Latn.jsonl"),
        })
        ctx.check(f"A12 {scr} refuses .jsonl FLORES files before training",
                  rc != 0 and "REFUSED" in out and ".jsonl" in out
                  and not any(c[0] == "probe_run.sh" for c in calls),
                  f"rc={rc} calls={calls} out={out[-400:]}")
        rc, out, calls = run_wrapper(scr, {"ALLOW_UNPINNED": "1", "ALLOW_NO_FLORES": "1"})
        ctx.check(f"A12 {scr} accepts ALLOW_NO_FLORES=1 with warning and skips --flores-src",
                  rc == 0 and "WARNING: ALLOW_NO_FLORES=1" in out
                  and any(c[0] == "e06_decode.py" and "--flores-src" not in c for c in calls),
                  f"rc={rc} calls={calls} out={out[-500:]}")

    # A11: failed probe_run.sh skips decode, secondary, and report; still packs artifacts; exits non-zero
    rc, out, calls = run_wrapper("e06_run.sh", {
        "ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores), "STUB_PROBE_FAIL": "e06",
    })
    ctx.check("A11 e06_run.sh skips decode, secondary, and report after failed probe_run.sh; still packs",
              rc != 0
              and "SKIPPING e06_decode.py" in out and "SKIPPING e06_report.py" in out
              and not any(c[0] in ("e06_decode.py", "e06_secondary.py", "e06_report.py") for c in calls)
              and (wsft / "results/e06_artifacts.tar.gz").is_file(),
              f"rc={rc} calls={calls} out={out[-500:]}")

    rc, out, calls = run_wrapper("e06_lr_run.sh", {
        "ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores), "STUB_PROBE_FAIL": "e06lr015",
    })
    dec_probes = [c[c.index("--probe-name") + 1] for c in calls if c[0] == "e06_decode.py"]
    ctx.check("A11 e06_lr_run.sh skips decode for failed rate only, skips report, still packs",
              rc != 0 and dec_probes == ["e06lr04"]
              and "SKIPPING e06_decode.py for e06lr015" in out
              and "SKIPPING e06_report.py --lr" in out
              and not any(c[0] == "e06_report.py" for c in calls)
              and (wsft / "results/e06_lr_artifacts.tar.gz").is_file(),
              f"rc={rc} dec_probes={dec_probes} calls={calls} out={out[-500:]}")

    # A14: failure in e06_secondary.py exits non-zero but does NOT stop report or packing
    for scr, art_nm in (("e06_run.sh", "e06_artifacts.tar.gz"), ("e06_lr_run.sh", "e06_lr_artifacts.tar.gz")):
        rc, out, calls = run_wrapper(scr, {
            "ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores), "STUB_SEC_RC": "1",
        })
        ctx.check(f"A14 {scr} e06_secondary.py failure exits non-zero but still runs report and packs",
                  rc != 0 and any(c[0] == "e06_secondary.py" for c in calls)
                  and any(c[0] == "e06_report.py" for c in calls)
                  and (wsft / "results" / art_nm).is_file()
                  and "phase0/e06_metrics_run.sh" in out,
                  f"rc={rc} calls={calls} out={out[-500:]}")

    # A13: E06_LR1_RESULTS missing or empty refused in e06_lr_run.sh
    rc, out, calls = run_wrapper("e06_lr_run.sh", {
        "ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores),
        "E06_LR1_RESULTS": str(sh_t / "nonexistent_lr1.tsv"),
    })
    ctx.check("A13 e06_lr_run.sh refuses explicitly set but missing E06_LR1_RESULTS",
              rc != 0 and "REFUSED" in out and "E06_LR1_RESULTS" in out
              and not any(c[0] == "probe_run.sh" for c in calls),
              f"rc={rc} calls={calls} out={out[-400:]}")

    empty_lr1 = sh_t / "empty_lr1.tsv"
    empty_lr1.write_text("", encoding="utf-8")
    rc, out, calls = run_wrapper("e06_lr_run.sh", {
        "ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores),
        "E06_LR1_RESULTS": str(empty_lr1),
    })
    ctx.check("A13 e06_lr_run.sh refuses explicitly set but empty E06_LR1_RESULTS",
              rc != 0 and "REFUSED" in out and "E06_LR1_RESULTS" in out
              and not any(c[0] == "probe_run.sh" for c in calls),
              f"rc={rc} calls={calls} out={out[-400:]}")

    # A13: exact finished-run counting ignores stray stage-1 or unknown-condition checkpoints
    for sub in ("results", "configs", "logs"):
        shutil.rmtree(wsft / sub, ignore_errors=True)
        (wsft / sub).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(wmt / "checkpoints", ignore_errors=True)
    (wsft / "configs/phase0_e06lr015").mkdir(parents=True, exist_ok=True)
    (wsft / "configs/phase0_e06lr015/matrix.json").write_text('{"controls_sha": "deadbeef0000"}\n', encoding="utf-8")
    ck_root = wmt / "checkpoints/phase0/deadbeef0000"
    for stray_nm in [f"ft_un_div_lr0.15_s{i}_st1" for i in range(5)] + [f"ft_other_lr0.15_s{i}_st2" for i in range(5)]:
        (ck_root / stray_nm).mkdir(parents=True, exist_ok=True)
        (ck_root / stray_nm / "final.pt").write_text("x", encoding="utf-8")
    rc, out, calls = run_wrapper("e06_lr_run.sh", {
        "ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores), "FAKE_DF_KB": "90000000",
    }, clean=False)
    ctx.check("A13 disk check ignores stray st1/other-condition checkpoints (30 runs remaining -> 100 GB > 85 GB)",
              rc != 0 and "NOT ENOUGH DISK" in out and "30 runs remaining" in out
              and not any(c[0] == "probe_run.sh" for c in calls),
              f"rc={rc} calls={calls} out={out[-400:]}")

    for sd in (42, 1, 2, 3, 4):
        real_ck = ck_root / f"ft_un_div_lr0.15_s{sd}_st2"
        real_ck.mkdir(parents=True, exist_ok=True)
        (real_ck / "final.pt").write_text("x", encoding="utf-8")
    rc, out, calls = run_wrapper("e06_lr_run.sh", {
        "ALLOW_UNPINNED": "1", "FLORES_DIR": str(wflores), "FAKE_DF_KB": "90000000",
    }, clean=False)
    lr_art_names = []
    if (wsft / "results/e06_lr_artifacts.tar.gz").is_file():
        with tarfile.open(wsft / "results/e06_lr_artifacts.tar.gz", "r:gz") as tf:
            lr_art_names = tf.getnames()
    ctx.check("A13/A14 5 real finished runs lower need to 85 GB (passes), and e06_lr_artifacts packs overridden DATA manifest & secondaries",
              rc == 0
              and any(n.endswith("data_override/manifest.json") for n in lr_art_names)
              and any(n.endswith("results/e06lr015_secondary.json") for n in lr_art_names)
              and any(n.endswith("results/e06lr04_secondary.json") for n in lr_art_names)
              and any("e06lr015_outputs" in n for n in lr_art_names)
              and any("e06lr04_outputs" in n for n in lr_art_names),
              f"rc={rc} lr_art={lr_art_names[:15]} out={out[-400:]}")
