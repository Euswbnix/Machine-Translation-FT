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
              use_disk_names=True, extra_ts=None):
    """Write a 4-column probe TSV. vals maps draft (or raw) condition -> list of news BLEUs."""
    lines = ["condition\tseed\ttestset\tbleu"]
    lines += [f"baseline\t-\t{ts}\t{b:.2f}" for ts, b in baseline]
    seeds = (42, 1, 2, 3, 4)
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

    # Gating: bridge Q1' not detected -> all three C1 contrasts by letter alone, no repetition reading
    rc, out = run_report(ctx, "--results", write_tsv(
        d / "r/q1_null.tsv",
        {**good, "ft_un_rep": flat(33.45)},
    ))
    ctx.check("Q1' not detected -> all three C1 contrasts reported by letter alone",
              rc == 0 and "Q1' — NOT DETECTED" in out
              and out.count("bridge Q1' did not replicate E0.5") == 3
              and "answers objection 1" not in out and "Just deduplicate" not in out,
              f"rc={rc} {out[-900:]}")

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
              and "QUALIFIES the outcome" in out and "[QUALIFIED:" in out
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

    # Outcome 4: Q1 reversed at either rate
    rc, out = run_report(
        ctx, "--lr",
        "--lr015", lr_tsv("o4_015", t(34.00), t(35.00), t(33.00)),
        "--lr04", lr_tsv("o4_04", t(34.50), t(33.50), t(34.50)),
    )
    ctx.check("E0.6-LR outcome 4 (Q1 reversed at 0.15 -> direction alone; Q2 reversed)",
              rc == 0 and "Q1 — REVERSED" in out and "reported by direction alone" in out
              and "not confined" not in out and "established down to" not in out
              and "Q2(0.15) — REVERSED" in out,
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
        "open(os.environ['CALL_LOG'], 'a').write(json.dumps(['e03_run_matrix.py'] + sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('--out-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "lrs = args[args.index('--lr-scales') + 1].split(',') if '--lr-scales' in args else ['1', '0.5', '0.15', '0.05']\n"
        "(out / 'matrix.json').write_text(json.dumps({'controls_sha': 'deadbeef0000'}))\n"
        "for lr in lrs:\n"
        "    (out / f'ft_un_div_lr{lr}.yaml').write_text(json.dumps({'checkpoint': {'dir': f'checkpoints/phase0/deadbeef0000/ft_un_div_lr{lr}'}}))\n"
        "(out / 'run_stage2.sh').write_text(\n"
        "    '#!/usr/bin/env bash\\n'\n"
        "    f'python train.py --config {out}/ft_un_div_lr${{LR}}.yaml --resume ck --reset-optimizer --seed 42 --suffix _s42_st2\\n'\n"
        ")\n",
        encoding="utf-8",
    )
    (fake_sft / "phase0/warm_cache.py").write_text(
        "import json, os, sys\n"
        "open(os.environ['CALL_LOG'], 'a').write(json.dumps(['warm_cache.py'] + sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    (fake_sft / "phase0/run_parallel.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "open(os.environ['CALL_LOG'], 'a').write(json.dumps(['run_parallel.py'] + sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "lr = args[args.index('--lr-scale') + 1]\n"
        "cwd = Path(args[args.index('--cwd') + 1])\n"
        "ck = cwd / f'checkpoints/phase0/deadbeef0000/ft_un_div_lr{lr}_s42_st2'\n"
        "ck.mkdir(parents=True, exist_ok=True)\n"
        "(ck / 'final.pt').write_text(json.dumps({'global_step': 115000}))\n",
        encoding="utf-8",
    )
    (fake_sft / "phase0/e03_collect.py").write_text(
        "import json, os, sys\n"
        "open(os.environ['CALL_LOG'], 'a').write(json.dumps(['e03_collect.py'] + sys.argv[1:]) + '\\n')\n",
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
        calls = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []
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
