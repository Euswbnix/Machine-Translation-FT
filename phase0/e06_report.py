#!/usr/bin/env python3
"""E0.6 and E0.6-LR — apply the pre-stated outcomes of the registered design.

Written before the runs, following phase0/e05_report.py: the contrasts, rule,
gating, and outcome readings are fixed in prereg_e06_draft.md + decisions_brief.md
(phase0/e06_decisions.json) so the numbers cannot choose the story.

THE RULE (unchanged from E0.5, phase0/probe_stats.py):
  A gap counts only if |gap| > noise_floor (the larger seed sd of the two sets)
  AND Welch's |t| > crit at 0.05 using the exact critical value at the fractional
  Welch-Satterthwaite df. Five seeds per set (--expect-seeds 5). A contrast that
  does not clear the rule is "not detected", printed with its bound max(noise, crit*se).
  No multiplicity correction enters the deciding rule; for E0.6, Holm-Bonferroni
  adjusted Welch p-values over the six primary contrasts (N, S, C1-beyond-coverage,
  C1-beyond-duplicates, C1-beyond-both, V) are printed beside them and decide nothing.

E0.6 MAIN MODE (default):
  python phase0/e06_report.py --results results/e06_probe.tsv \\
      [--logdir logs/phase0_e06] [--expect-seeds 5]

E0.6-LR MODE (--lr):
  python phase0/e06_report.py --lr \\
      --lr015 results/e06lr015_probe.tsv --lr04 results/e06lr04_probe.tsv \\
      [--lr1 results/e06_probe.tsv] [--logdir015 ...] [--logdir04 ...] [--expect-seeds 5]

FAIL-CLOSED: missing files, malformed rows, duplicate aliases/seeds, missing sets,
wrong seed count, missing baseline on newstest2014, or undefined Welch on any
deciding contrast -> prints NO DECISION and exits 2. Exit 0 means every registered
outcome was decided and named.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_stats import contrast, mean_sd  # noqa: E402

SETS = (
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
UN_TRIPLE = ("ft_un_div", "ft_un_rep", "ft_un_random")

# e06_build.py writes ft_un_* names on disk (SET_FILE) because e03_collect.py accepts
# only ft_[a-z0-9_]+. Accept either on-disk names or draft names, never both for one set.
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

PRIMARY_SPECS = (
    ("N", "R0", "A_narrow"),
    ("S", "A_narrow", "ft_un_div"),
    ("C1-beyond-coverage", "div_narrow", "ft_un_rep"),
    ("C1-beyond-duplicates", "div_dd", "rep_dedup"),
    ("C1-beyond-both", "div_narrow_dd", "rep_dedup"),
    ("V", "ft_un_div", "div_narrow"),
)
GATE_SPECS = (
    ("P", "R0", "ft_un_div"),
    ("Q1'", "ft_un_div", "ft_un_rep"),
    ("Q2'", "ft_un_random", "ft_un_div"),
)
ALL_SPECS = GATE_SPECS + PRIMARY_SPECS

THRESHOLD = 0.02            # applied-token imbalance the protocol flags
EVAL_RE = re.compile(r"Step\s+([0-9,]+)\s*\|\s*Valid BLEU:\s*([0-9.]+)")
TOK_RE = re.compile(r"Tok\(applied\)\s+([0-9.]+)B")


def canonical_name(cond: str) -> str:
    return DISK_TO_DRAFT.get(cond, cond)


def alias_candidates(canon: str, raw_map: dict[str, str] | None = None) -> list[str]:
    out: list[str] = []
    if raw_map and canon in raw_map:
        out.append(raw_map[canon])
    disk = DRAFT_TO_DISK.get(canon)
    for nm in (disk, canon):
        if nm and nm not in out:
            out.append(nm)
    return out


def read_results(path: Path) -> tuple[dict[str, dict[str, list[float]]], dict[str, str]]:
    """Parse a 4-column results TSV (condition seed testset bleu).
    Returns ({canonical_cond: {testset: [bleu, ...]}}, {canonical_cond: raw_name}).
    Raises ValueError on malformed lines, duplicate aliases, or duplicate seeds."""
    res: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    raw_names: dict[str, str] = {}
    seen_seeds: set[tuple[str, str, str]] = set()
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        parts = raw_line.split()
        if not parts:
            continue
        if lineno == 1 and parts[0].lower() == "condition":
            continue
        if len(parts) != 4:
            raise ValueError(f"{path}:{lineno}: expected 4 columns, got {len(parts)}: {raw_line!r}")
        raw_cond, seed, testset, bleu_s = parts
        try:
            bleu = float(bleu_s)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: non-numeric BLEU {bleu_s!r}") from exc
        if not math.isfinite(bleu):
            raise ValueError(f"{path}:{lineno}: non-finite BLEU {bleu_s!r}")
        canon = canonical_name(raw_cond)
        if canon in raw_names and raw_names[canon] != raw_cond:
            raise ValueError(
                f"{path}:{lineno}: both {raw_names[canon]!r} and {raw_cond!r} map to {canon!r}"
            )
        raw_names[canon] = raw_cond
        key = (canon, seed, testset)
        if key in seen_seeds:
            raise ValueError(f"{path}:{lineno}: duplicate row for ({canon}, seed={seed}, {testset})")
        seen_seeds.add(key)
        res[canon][testset].append(bleu)
    return {k: dict(v) for k, v in res.items()}, raw_names


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values over the given contrast->p mapping.

    Sorted ascending p_(0) <= ... <= p_(m-1):
        adj_(i) = min(1.0, max_{0 <= j <= i} (m - j) * p_(j)).
    Ties receive identical adjusted p-values regardless of tie-break order.
    Reported only; decides nothing (decisions_brief.md OD 9).
    """
    items = list(pvals.items())
    m = len(items)
    if m == 0:
        return {}
    for k, p in items:
        if p is None or not isinstance(p, (int, float)) or math.isnan(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"invalid p-value for {k!r}: {p!r}")
    order = sorted(range(m), key=lambda i: (items[i][1], items[i][0]))
    adj: dict[str, float] = {}
    running = 0.0
    for rank, idx in enumerate(order):
        name, p = items[idx]
        running = max(running, (m - rank) * float(p))
        adj[name] = min(1.0, running)
    return {name: adj[name] for name, _ in items}


def print_table(r: dict[str, dict[str, list[float]]], order: tuple[str, ...],
                testsets: list[str], base: dict[str, float]) -> None:
    cols = "  ".join(f"{ts:>22s}" for ts in testsets)
    print(f"{'set':<16s}  {cols}")
    print("-" * (18 + 24 * len(testsets)))
    bcells = []
    for ts in testsets:
        bcells.append(f"{base[ts]:>22.2f}" if ts in base else f"{'-':>22s}")
    print(f"{'baseline':<16s}  " + "  ".join(bcells))
    for cond in order:
        if cond not in r:
            continue
        cells = []
        for ts in testsets:
            vals = r[cond].get(ts)
            if not vals:
                cells.append(f"{'-':>22s}")
            else:
                m, sd = mean_sd(vals)
                if ts in base:
                    d = m - base[ts]
                    cells.append(f"{m:6.2f}±{sd:4.2f} ({d:+5.2f})")
                else:
                    cells.append(f"{m:6.2f}±{sd:4.2f}        ")
        print(f"{cond:<16s}  " + "  ".join(f"{c:>22s}" for c in cells))


def show(label: str, c: dict | None, holm_p: float | None = None) -> None:
    if c is None:
        print(f"  {label}: Welch undefined (zero seed variance on both sides, or too few seeds)")
        return
    verdict = "DETECTED" if c["clear"] else "not detected"
    hstr = f", Holm p = {holm_p:.3f} (decides nothing)" if holm_p is not None else ""
    print(f"  {label}: gap {c['gap']:+.2f} BLEU | noise floor {c['noise']:.2f} | "
          f"Welch t = {c['t']:.2f}, df = {c['df']:.2f}, crit = {c['crit']:.2f}, "
          f"p = {c['p']:.3f}{hstr} -> {verdict}")
    print(f"      smallest gap this rule could have called with these seeds: {c['bound']:.2f} BLEU")


def find_logs(logdir: Path | None, canon: str, raw_map: dict[str, str] | None = None) -> list[Path]:
    if not logdir or not logdir.exists():
        return []
    found: dict[Path, None] = {}
    for cand in alias_candidates(canon, raw_map):
        for p in sorted(logdir.glob(f"{cand}_lr*_s*_st2.log")):
            found[p] = None
    return sorted(found)


def applied_tokens_from_logs(logdir: Path | None, canon: str,
                             raw_map: dict[str, str] | None = None) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for f in find_logs(logdir, canon, raw_map):
        matches = TOK_RE.findall(f.read_text(encoding="utf-8", errors="replace"))
        out[f.name] = float(matches[-1]) if matches else None
    return out


def applied(results: Path, logdir: Path | None, names: tuple[str, ...],
            raw_map: dict[str, str] | None = None) -> tuple[dict[str, float], str]:
    """-> ({canonical_set: mean applied target tokens}, how).
    Exact counts from <results>.meta.json; 4-decimal log lines only as fallback."""
    meta = results.with_suffix(".meta.json")
    try:
        budget = json.loads(meta.read_text(encoding="utf-8")).get("budget", {})
    except (OSError, ValueError):
        budget = {}
    means: dict[str, float] = {}
    for nm in names:
        cands = set(alias_candidates(nm, raw_map))
        vals = [v.get("applied_target_tokens") for k, v in budget.items()
                if k.rsplit(" ", 1)[0] in cands]
        if vals and all(isinstance(x, (int, float)) and x > 0 for x in vals):
            means[nm] = sum(vals) / len(vals)
    if len(means) == len(names):
        return means, "exact counts"
    means = {}
    if logdir and logdir.exists():
        for nm in names:
            vals = [v for v in applied_tokens_from_logs(logdir, nm, raw_map).values() if v is not None]
            if vals:
                means[nm] = 1e9 * sum(vals) / len(vals)
    return means, "training logs, 4 decimals: rounding alone is about 0.14 points"


def late_slope(logdir: Path | None, canon: str, raw_map: dict[str, str] | None = None):
    """Mean dev-BLEU change per step over the second half of fine-tuning, and span."""
    logs = find_logs(logdir, canon, raw_map)
    if not logs:
        return None
    slopes, spans = [], []
    for f in logs:
        pts = [(int(s.replace(",", "")), float(b))
               for s, b in EVAL_RE.findall(f.read_text(encoding="utf-8", errors="replace"))]
        if len(pts) < 3:
            continue
        (s0, _), (s1, _), (sn, bn) = pts[0], pts[1], pts[-1]
        mid = min(pts[:-1], key=lambda q: abs(q[0] - (s0 + sn) / 2))
        if sn == mid[0]:
            continue
        slopes.append((bn - mid[1]) / (sn - mid[0]))
        spans.append(sn - s0 + (s1 - s0))
    if not slopes:
        return None
    return sum(slopes) / len(slopes), sum(spans) / len(spans)


def token_pair(label: str, a: str, b: str, c: dict | None, tok: dict[str, float], how: str,
               logdir: Path | None, raw_map: dict[str, str] | None = None) -> str:
    if a not in tok or b not in tok:
        print(f"  tokens applied, {label}: NOT REPORTED — no counts in the results meta and none in the logs")
        return " [tokens applied not reported]"
    ta, tb = tok[a], tok[b]
    imb = abs(ta - tb) / ((ta + tb) / 2)
    more = a if ta > tb else b
    over = imb > THRESHOLD
    print(f"  tokens applied, {label} ({how}): {a} {ta / 1e6:.3f}M vs {b} {tb / 1e6:.3f}M — "
          f"{imb * 100:.2f}% more for {more} "
          + ("(ABOVE the 2% the protocol set)" if over else "(within the 2% the protocol set)"))
    sl = [late_slope(logdir, x, raw_map) for x in (a, b)]
    if any(s is None for s in sl) or c is None:
        print("      its effect is NOT BOUNDED: no dev-BLEU trace in the training logs")
        return " [token imbalance above 2% and not bounded]" if over else ""
    steep = max(abs(sl[0][0]), abs(sl[1][0]))
    span = max(sl[0][1], sl[1][1])
    bound = imb * span * steep
    qualifies = bound > c["noise"]
    print(f"      worth at most {bound:.3f} BLEU: {imb * 100:.2f}% of {span:,.0f} steps at the steeper late "
          f"dev slope ({steep * 1000:.4f} BLEU per 1,000 steps); noise floor {c['noise']:.2f} -> "
          + ("QUALIFIES the outcome" if qualifies else "immaterial"))
    return (f" [QUALIFIED: the token imbalance could be worth {bound:.2f} BLEU, above the noise floor]"
            if qualifies else "")


def dev_bleu_curves(logdir: Path | None, names: tuple[str, ...],
                    raw_map: dict[str, str] | None = None) -> dict[str, dict[int, float]]:
    """Per-condition mean Valid BLEU at each logged step across available run logs."""
    curves: dict[str, dict[int, float]] = {}
    if not logdir or not logdir.exists():
        return curves
    for nm in names:
        by_step: dict[int, list[float]] = collections.defaultdict(list)
        for f in find_logs(logdir, nm, raw_map):
            seen_in_file: dict[int, float] = {}
            for s, b in EVAL_RE.findall(f.read_text(encoding="utf-8", errors="replace")):
                seen_in_file[int(s.replace(",", ""))] = float(b)
            for step, val in seen_in_file.items():
                by_step[step].append(val)
        if by_step:
            curves[nm] = {step: sum(vs) / len(vs) for step, vs in sorted(by_step.items())}
    return curves


def print_dev_curves(logdir: Path | None, specs: tuple[tuple[str, str, str], ...],
                     names: tuple[str, ...], raw_map: dict[str, str] | None = None) -> None:
    print("\nDEV-BLEU CURVE (intermediate trainer dev evaluations; reported and deciding nothing):")
    curves = dev_bleu_curves(logdir, names, raw_map)
    if not curves:
        print("  not reported (no dev-BLEU traces found in --logdir)")
        return
    steps = sorted({st for d in curves.values() for st in d})
    if not steps:
        print("  not reported (no dev-BLEU steps parsed)")
        return
    hdr = f"  {'contrast':<22s} " + " ".join(f"{st:>8d}" for st in steps)
    print(hdr)
    for label, a, b in specs:
        ca, cb = curves.get(a, {}), curves.get(b, {})
        cells = []
        for st in steps:
            if st in ca and st in cb:
                cells.append(f"{ca[st] - cb[st]:+8.2f}")
            else:
                cells.append(f"{'-':>8s}")
        print(f"  {label:<22s} " + " ".join(cells))


def outcome_state(c: dict) -> str:
    """'POS' (detected in registered direction), 'NEG' (reversed), or 'NULL' (not detected)."""
    if not c["clear"]:
        return "NULL"
    return "POS" if c["gap"] > 0 else "NEG"


def validate_tsv(path: Path, need_sets: tuple[str, ...], news: str, expect_seeds: int, label: str = ""):
    prefix = f"{label}: " if label else ""
    if not path.exists():
        print(f"NO DECISION — {prefix}no results file at {path}")
        return None
    try:
        r, raw_map = read_results(path)
    except (OSError, ValueError) as exc:
        print(f"NO DECISION — {prefix}bad results file: {exc}")
        return None
    missing = [c for c in need_sets if c not in r or news not in r[c]]
    if missing:
        print(f"NO DECISION — {prefix}no {news} rows for: {', '.join(missing)}")
        return None
    wrong = [f"{c} ({len(r[c][news])} of {expect_seeds})" for c in need_sets
             if len(r[c][news]) != expect_seeds]
    if wrong:
        print(f"NO DECISION — {prefix}wrong seed count on {news}: {', '.join(wrong)}")
        return None
    base = {ts: v[0] for ts, v in r["baseline"].items() if v} if "baseline" in r else {}
    if news not in base:
        print(f"NO DECISION — {prefix}no baseline row on {news}")
        return None
    return r, raw_map, base


def report_e06(a) -> int:
    parsed = validate_tsv(a.results, SETS, a.news, a.expect_seeds)
    if parsed is None:
        return 2
    r, raw_map, base = parsed

    extra_ts = [t.strip() for t in a.indomain.split(",") if t.strip()]
    # Include flores_devtest automatically if present in the TSV
    present_extra = sorted({ts for c in SETS for ts in r[c] if ts != a.news and ts not in extra_ts})
    testsets = [a.news] + extra_ts + present_extra
    print_table(r, SETS, testsets, base)

    n_scores = lambda c: r[c][a.news]
    cs: dict[str, dict | None] = {
        label: contrast(n_scores(ca), n_scores(cb))
        for label, ca, cb in ALL_SPECS
    }

    prim_defined = all(cs[label] is not None for label, _, _ in PRIMARY_SPECS)
    holm = (holm_adjust({label: cs[label]["p"] for label, _, _ in PRIMARY_SPECS})
            if prim_defined else {})

    print(f"\nPRECONDITION AND BRIDGES ({a.news}; E0.5 rule, no correction):")
    for label, ca, cb in GATE_SPECS:
        show(f"{label} ({ca} - {cb})", cs[label])

    print(f"\nPRIMARY CONTRASTS ({a.news}; E0.5 rule decides; Holm over the 6 primary contrasts decides nothing):")
    print(f"  {'contrast':<22s} {'definition':<28s} {'gap':>7s} {'noise':>6s} {'t':>7s} "
          f"{'df':>5s} {'crit':>6s} {'p':>6s} {'Holm_p*':>8s} {'bound':>6s}  rule")
    for label, ca, cb in PRIMARY_SPECS:
        c = cs[label]
        defn = f"{ca} - {cb}"
        if c is None:
            print(f"  {label:<22s} {defn:<28s}  Welch undefined")
        else:
            verdict = "DETECTED" if c["clear"] else "not detected"
            hp = f"{holm[label]:8.3f}" if label in holm else f"{'n/a':>8s}"
            print(f"  {label:<22s} {defn:<28s} {c['gap']:+7.2f} {c['noise']:6.2f} {c['t']:7.2f} "
                  f"{c['df']:5.2f} {c['crit']:6.2f} {c['p']:6.3f} {hp} {c['bound']:6.2f}  {verdict}")
    print("  * Holm_p is Holm-Bonferroni adjusted over the 6 primary contrasts (N, S, C1-beyond-coverage, "
          "C1-beyond-duplicates, C1-beyond-both, V); reported only and decides nothing (OD 9).")
    for label, ca, cb in PRIMARY_SPECS:
        show(f"{label} ({ca} - {cb})", cs[label], holm.get(label))

    print(f"\nREPORTED, DECIDING NOTHING ({a.news}):")
    show("R0 - ft_un_random (removing repeated rows from random text)",
         contrast(n_scores("R0"), n_scores("ft_un_random")))
    show("A_narrow - ft_un_random",
         contrast(n_scores("A_narrow"), n_scores("ft_un_random")))

    for ts in testsets[1:]:
        if all(ts in r[c] for c in SETS):
            vals = "  ".join(f"{c} {mean_sd(r[c][ts])[0]:.2f}" for c in SETS)
            b = f" (baseline {base[ts]:.2f})" if ts in base else ""
            print(f"\nREPORTED, DECIDING NOTHING ({ts}):")
            print(f"  means: {vals}{b}")
            if ts == "heldout_un":
                ho_s = contrast(r["A_narrow"][ts], r["ft_un_div"][ts])
                ho_n = contrast(r["R0"][ts], r["A_narrow"][ts])
                show("heldout_un: A_narrow - ft_un_div", ho_s)
                if ho_s is not None and ho_s["clear"] and ho_s["gap"] > 0:
                    print(f"      in-domain reading (reading only, never a verdict): ft_un_div is detected "
                          f"below A_narrow on heldout_un by {ho_s['gap']:.2f} BLEU; the in-domain loss is "
                          f"not explained by source word-type count alone, since the two sets match on it. "
                          f"In-domain coverage and genre or style both remain open.")
                else:
                    print("      no in-domain reading offered for this outcome.")
                show("heldout_un: R0 - A_narrow (verdict and bound only, no reading)", ho_n)

    print_dev_curves(a.logdir, ALL_SPECS, SETS, raw_map)

    tok, how = applied(a.results, a.logdir, SETS, raw_map)
    print("\nTOKENS (the arms are matched in sentence pairs seen, not in tokens):")
    notes: dict[str, str] = {}
    for label, ca, cb in ALL_SPECS:
        notes[label] = token_pair(label, ca, cb, cs[label], tok, how, a.logdir, raw_map)

    undef = [label for label, _, _ in ALL_SPECS if cs[label] is None]
    if undef:
        print("\nNO DECISION — Welch undefined in: " + ", ".join(undef)
              + " (zero seed variance on both sides, or too few seeds)")
        return 2

    # ---- Pre-stated outcomes (prereg_e06_draft.md + decisions_brief.md) ----
    p, q1, q2 = cs["P"], cs["Q1'"], cs["Q2'"]
    cn, cs_ = cs["N"], cs["S"]
    c1c, c1d, c1b, cv = cs["C1-beyond-coverage"], cs["C1-beyond-duplicates"], cs["C1-beyond-both"], cs["V"]

    st_p, st_q1, st_q2 = outcome_state(p), outcome_state(q1), outcome_state(q2)
    st_n, st_s = outcome_state(cn), outcome_state(cs_)
    st_c1c, st_c1d, st_c1b, st_v = (
        outcome_state(c1c), outcome_state(c1d), outcome_state(c1b), outcome_state(cv)
    )

    p_holds = st_p == "POS"
    q1_holds = st_q1 == "POS"
    q2_holds = st_q2 == "POS"
    ns_allowed = p_holds and q2_holds

    n_letter = {"POS": "N+", "NULL": "N0", "NEG": "N-"}[st_n]
    s_letter = {"POS": "S+", "NULL": "S0", "NEG": "S-"}[st_s]
    n_half = cn["crit"] * cn["se"]
    n_ci_lo, n_ci_hi = cn["gap"] - n_half, cn["gap"] + n_half
    n_full_gap = (n_letter == "N+") and (s_letter == "S0") and (n_ci_lo <= p["gap"] <= n_ci_hi)

    print("\nPRE-STATED OUTCOMES (prereg_e06_draft.md with decisions_brief.md applied):")

    # Bridges
    nq1, nq2 = notes["Q1'"], notes["Q2'"]
    if q1_holds:
        print(f"Q1' — REPLICATES E0.5: ft_un_div is above ft_un_rep by {q1['gap']:.2f} BLEU "
              f"(never pooled with E0.5's numbers).{nq1}")
    elif st_q1 == "NEG":
        print(f"Q1' — REVERSED (does not replicate E0.5): ft_un_rep is above ft_un_div by "
              f"{-q1['gap']:.2f} BLEU. The C1 contrasts (C1-beyond-coverage, C1-beyond-duplicates, "
              f"C1-beyond-both) are reported by their letters alone.{nq1}")
    else:
        print(f"Q1' — NOT DETECTED (does not replicate E0.5): gap {q1['gap']:+.2f} BLEU "
              f"(bound {q1['bound']:.2f} BLEU). The C1 contrasts (C1-beyond-coverage, "
              f"C1-beyond-duplicates, C1-beyond-both) are reported by their letters alone.{nq1}")

    if q2_holds:
        print(f"Q2' — REPLICATES E0.5: ft_un_random is above ft_un_div by {q2['gap']:.2f} BLEU "
              f"(never pooled with E0.5's numbers).{nq2}")
    elif st_q2 == "NEG":
        print(f"Q2' — REVERSED (does not replicate E0.5): ft_un_div is above ft_un_random by "
              f"{-q2['gap']:.2f} BLEU. N and S are reported by their letters alone: no joint reading "
              f"(not even as a division of P) and no reading about the cause of E0.5's Q2.{nq2}")
    else:
        print(f"Q2' — NOT DETECTED (does not replicate E0.5): gap {q2['gap']:+.2f} BLEU "
              f"(bound {q2['bound']:.2f} BLEU). N and S are reported by their letters alone: no joint "
              f"reading (not even as a division of P) and no reading about the cause of E0.5's Q2.{nq2}")

    # Precondition P
    if p_holds:
        print(f"P — HOLDS (detected): R0 is above ft_un_div by {p['gap']:.2f} BLEU; "
              f"there is a gap to divide.{notes['P']}")
    elif st_p == "NEG":
        print(f"P — REVERSED: ft_un_div is above R0 by {-p['gap']:.2f} BLEU. N and S are reported by "
              f"their letters alone and no reading about narrowness is offered: there is no gap to divide.{notes['P']}")
    else:
        print(f"P — NOT DETECTED: gap {p['gap']:+.2f} BLEU (bound {p['bound']:.2f} BLEU). N and S are "
              f"reported by their letters alone and no reading about narrowness is offered: there is no gap to divide.{notes['P']}")

    # N, S, and Joint (N, S)
    if not ns_allowed:
        reasons = []
        if not p_holds:
            reasons.append("precondition P did not hold")
        if not q2_holds:
            reasons.append("bridge Q2' did not replicate E0.5")
        why = " and ".join(reasons)
        n_b = f"; bound {cn['bound']:.2f} BLEU" if n_letter == "N0" else ""
        s_b = f"; bound {cs_['bound']:.2f} BLEU" if s_letter == "S0" else ""
        print(f"N — {n_letter} (gap {cn['gap']:+.2f} BLEU{n_b}; Holm p = {holm['N']:.3f}, decides nothing): "
              f"reported by letter alone ({why}).{notes['N']}")
        print(f"S — {s_letter} (gap {cs_['gap']:+.2f} BLEU{s_b}; Holm p = {holm['S']:.3f}, decides nothing): "
              f"reported by letter alone ({why}).{notes['S']}")
        print(f"JOINT (N, S) — no joint reading offered ({n_letter}, {s_letter}; {why}).")
    else:
        if n_letter == "N+":
            sub = "N+ at the full gap" if n_full_gap else "N+ not at the full gap"
            tail = (
                "The capped set's cost is then consistent with the whole gap P; which words are "
                "missing, and what else the caps change, are not tested."
                if n_full_gap else
                "The capped set has a detected cost; the rest of P gets no reading from N, and "
                "no share wording is used."
            )
            print(f"N — {sub}: A_narrow is below R0 by {cn['gap']:.2f} BLEU "
                  f"(95% Welch CI [{n_ci_lo:.2f}, {n_ci_hi:.2f}], observed P = {p['gap']:.2f}; "
                  f"Holm p = {holm['N']:.3f}, decides nothing). The vocabulary-capped random set "
                  f"costs news BLEU: narrower vocabulary, plus whatever else the caps change. Its "
                  f"measured QE, literalness and genre stay at the random level, but its French "
                  f"recurrence is not measured and it holds more top-band rows than R0 (11.7% "
                  f"against 9.1%). Narrowness is therefore a candidate part of the gap P; this does "
                  f"not show it is the top band's mechanism (A_narrow lacks different words from the "
                  f"diverse half and is matched on \\w+ types rather than the pieces the model sees). "
                  f"This is consistent with Saunders & DeNeefe and is credited to them as the "
                  f"hypothesis. {tail}{notes['N']}")
        elif n_letter == "N0":
            print(f"N — N0 (not detected): gap {cn['gap']:+.2f} BLEU (bound {cn['bound']:.2f} BLEU; "
                  f"Holm p = {holm['N']:.3f}, decides nothing). No reading about narrowness.{notes['N']}")
        else:
            print(f"N — N- (reversed): A_narrow is better than R0 by {-cn['gap']:.2f} BLEU "
                  f"(Holm p = {holm['N']:.3f}, decides nothing). Reported by direction alone; "
                  f"the cause of Q2 stays open.{notes['N']}")

        if s_letter == "S+":
            print(f"S — S+ (detected): ft_un_div is below A_narrow by {cs_['gap']:.2f} BLEU "
                  f"(Holm p = {holm['S']:.3f}, decides nothing). QE selection costs something beyond "
                  f"source word-type count: QE level, literal or formulaic French, or genre, which "
                  f"this design does not separate. This does not rule out narrowing: A_narrow matches "
                  f"the type count, not which words are missing, so S may partly absorb a vocabulary "
                  f"effect.{notes['S']}")
        elif s_letter == "S0":
            print(f"S — S0 (not detected): gap {cs_['gap']:+.2f} BLEU (bound {cs_['bound']:.2f} BLEU; "
                  f"Holm p = {holm['S']:.3f}, decides nothing). No reading.{notes['S']}")
        else:
            print(f"S — S- (reversed): ft_un_div is better than A_narrow by {-cs_['gap']:.2f} BLEU "
                  f"(Holm p = {holm['S']:.3f}, decides nothing). Reported by direction alone; no reading.{notes['S']}")

        # Joint reading (all 6 cases of prereg_e06_draft.md lines 352-364)
        if n_letter == "N-" or s_letter == "S-":
            print(f"JOINT (N, S) — no joint reading offered ({n_letter}, {s_letter}): each reversed "
                  f"contrast is reported by direction alone; the other is read by its own outcome above.")
        elif n_full_gap:
            print(f"JOINT (N, S) — N+ at the full gap and S0: the capped set's cost ({cn['gap']:.2f} BLEU) "
                  f"is consistent with the whole gap P ({p['gap']:.2f} BLEU); no remaining cost is "
                  f"detected (S bound {cs_['bound']:.2f} BLEU); which words are missing, and what else "
                  f"the caps change, are not tested.")
        elif n_letter == "N+" and s_letter == "S0":
            print(f"JOINT (N, S) — N+ not at the full gap and S0: the capped set has a detected cost "
                  f"({cn['gap']:.2f} BLEU); the rest of P has no reading, and no remaining cost is "
                  f"detected (S bound {cs_['bound']:.2f} BLEU).")
        elif n_letter == "N0" and s_letter == "S+":
            print(f"JOINT (N, S) — N0 and S+: the rest of QE selection has a detected cost "
                  f"({cs_['gap']:.2f} BLEU); N is not detected (bound {cn['bound']:.2f} BLEU), and "
                  f"S may partly absorb a vocabulary effect.")
        elif n_letter == "N+" and s_letter == "S+":
            print(f"JOINT (N, S) — N+ and S+: both contribute. N = {cn['gap']:+.2f} BLEU "
                  f"(bound {cn['bound']:.2f} BLEU), S = {cs_['gap']:+.2f} BLEU (bound {cs_['bound']:.2f} BLEU). "
                  f"Each part is reported as a gap with its bound, never as a share.")
        else:
            print(f"JOINT (N, S) — N0 and S0: the design could not divide the gap P ({p['gap']:.2f} BLEU); "
                  f"N bound {cn['bound']:.2f} BLEU, S bound {cs_['bound']:.2f} BLEU.")

    # C1 contrasts (gated by Q1')
    c1_word = {"POS": "YES", "NULL": "NOT DETECTED", "NEG": "REVERSED"}
    if not q1_holds:
        for lbl, c_obj, st_obj in (
            ("C1-beyond-coverage", c1c, st_c1c),
            ("C1-beyond-duplicates", c1d, st_c1d),
            ("C1-beyond-both", c1b, st_c1b),
        ):
            btxt = f"; bound {c_obj['bound']:.2f} BLEU" if st_obj == "NULL" else ""
            print(f"{lbl} — {c1_word[st_obj]} (gap {c_obj['gap']:+.2f} BLEU{btxt}; "
                  f"Holm p = {holm[lbl]:.3f}, decides nothing): reported by letter alone "
                  f"(bridge Q1' did not replicate E0.5).{notes[lbl]}")
    else:
        if st_c1c == "POS":
            print(f"C1-beyond-coverage — YES: ft_un_rep is worse than div_narrow by {c1c['gap']:.2f} BLEU "
                  f"(Holm p = {holm['C1-beyond-coverage']:.3f}, decides nothing). The repetitive half is "
                  f"worse than a repetition-free set from the top band with the same size, length "
                  f"histogram, source and coverage (source and French word types within ±2%, French at "
                  f"6.5M tokens; narrowing acts only on rows under 36 tokens). The repetitive half, with "
                  f"its exact duplicates and French-side features left free (and whatever choosing "
                  f"div_narrow's rows by their rarest word's frequency shifts), costs beyond that "
                  f"coverage measure, which answers objection 1 for that measure only. It is not shown "
                  f"that repetition alone does; C1-beyond-duplicates addresses the duplicates."
                  f"{notes['C1-beyond-coverage']}")
        elif st_c1c == "NULL":
            print(f"C1-beyond-coverage — NOT DETECTED: gap {c1c['gap']:+.2f} BLEU "
                  f"(bound {c1c['bound']:.2f} BLEU; Holm p = {holm['C1-beyond-coverage']:.3f}, decides "
                  f"nothing). E0.5's Q1 gap cannot be separated from coverage. C1 is written as \"the "
                  f"repetitive half, which is also lexically narrower\", and coverage (Saunders & "
                  f"DeNeefe) is stated as an account this design cannot rule out; any text that reads "
                  f"Q1's gap as repetition rather than the bundle must be corrected."
                  f"{notes['C1-beyond-coverage']}")
        else:
            print(f"C1-beyond-coverage — REVERSED: div_narrow is worse than ft_un_rep by "
                  f"{-c1c['gap']:.2f} BLEU (Holm p = {holm['C1-beyond-coverage']:.3f}, decides nothing). "
                  f"Reported by direction alone; no reading in terms of repetition, coverage or "
                  f"duplicates.{notes['C1-beyond-coverage']}")

        if st_c1d == "POS":
            print(f"C1-beyond-duplicates — YES: rep_dedup is worse than div_dd by {c1d['gap']:.2f} BLEU "
                  f"(Holm p = {holm['C1-beyond-duplicates']:.3f}, decides nothing). The repetitive half "
                  f"without its exact duplicate sources is still worse than a diverse set length-matched "
                  f"to it, with vocabulary and French-side features left free. \"Just deduplicate\", in "
                  f"its exact form, does not remove the effect. Near-duplicates are not addressed "
                  f"(they are in W4).{notes['C1-beyond-duplicates']}")
        elif st_c1d == "NULL":
            print(f"C1-beyond-duplicates — NOT DETECTED: gap {c1d['gap']:+.2f} BLEU "
                  f"(bound {c1d['bound']:.2f} BLEU; Holm p = {holm['C1-beyond-duplicates']:.3f}, decides "
                  f"nothing). Repetition's cost cannot be shown once exact duplicate sources are removed; "
                  f"this does not show that deduplication suffices (remedies are W4)."
                  f"{notes['C1-beyond-duplicates']}")
        else:
            print(f"C1-beyond-duplicates — REVERSED: div_dd is worse than rep_dedup by "
                  f"{-c1d['gap']:.2f} BLEU (Holm p = {holm['C1-beyond-duplicates']:.3f}, decides nothing). "
                  f"Reported by direction alone; no reading about repetition is offered."
                  f"{notes['C1-beyond-duplicates']}")

        if st_c1b == "POS":
            print(f"C1-beyond-both — YES: rep_dedup is worse than div_narrow_dd by {c1b['gap']:.2f} BLEU "
                  f"(Holm p = {holm['C1-beyond-both']:.3f}, decides nothing). The repetitive side without "
                  f"its exact duplicate sources is still worse than a diverse set of the same size, "
                  f"length histogram, source and coverage (source and French word types within ±2%, "
                  f"French at 6.0M tokens). It costs beyond exact duplicates and that coverage measure "
                  f"together, with French-side features and whatever rarest-word selection shifts left "
                  f"free. It is not shown that repetition alone does.{notes['C1-beyond-both']}")
        elif st_c1b == "NULL":
            print(f"C1-beyond-both — NOT DETECTED: gap {c1b['gap']:+.2f} BLEU "
                  f"(bound {c1b['bound']:.2f} BLEU; Holm p = {holm['C1-beyond-both']:.3f}, decides "
                  f"nothing). No reading.{notes['C1-beyond-both']}")
        else:
            print(f"C1-beyond-both — REVERSED: div_narrow_dd is worse than rep_dedup by "
                  f"{-c1b['gap']:.2f} BLEU (Holm p = {holm['C1-beyond-both']:.3f}, decides nothing). "
                  f"Reported by direction alone; no reading.{notes['C1-beyond-both']}")

        if st_c1c == "POS" and st_c1d == "POS":
            print("Note (C1 pair): both C1-beyond-coverage and C1-beyond-duplicates are YES, so neither "
                  "strand alone explains the gap (the repetitive side costs more beyond coverage with "
                  "duplicates present and beyond exact duplicates with coverage not matched). "
                  "C1-beyond-both is reported beside them by its own outcome above; it is the only "
                  "contrast that holds both fixed, and no reading combines it with the other two beyond "
                  "what each states.")

    # V (registered by OD 18)
    if st_v == "POS":
        c1c_tag = {"POS": "detected (YES)", "NULL": "not detected", "NEG": "reversed"}[st_c1c]
        print(f"V — DETECTED: div_narrow is below ft_un_div by {cv['gap']:.2f} BLEU "
              f"(Holm p = {holm['V']:.3f}, decides nothing). Narrowing the non-repetitive half's "
              f"vocabulary by rarest-word selection (which acts only on rows under 36 tokens and may "
              f"also shift genre or difficulty) cost BLEU. It does not show that vocabulary size did. "
              f"C1-beyond-coverage is reported beside it as {c1c_tag} (bound {c1c['bound']:.2f} BLEU), "
              f"and neither account is called the leading one.{notes['V']}")
    elif st_v == "NULL":
        print(f"V — NOT DETECTED: gap {cv['gap']:+.2f} BLEU (bound {cv['bound']:.2f} BLEU; "
              f"Holm p = {holm['V']:.3f}, decides nothing). No reading.{notes['V']}")
    else:
        print(f"V — REVERSED: div_narrow is above ft_un_div by {-cv['gap']:.2f} BLEU "
              f"(Holm p = {holm['V']:.3f}, decides nothing). Reported by direction alone.{notes['V']}")

    print("E0.6 is an explanatory probe, not a gate.")
    return 0


def report_e06_lr(a) -> int:
    if not a.lr015 or not a.lr04:
        print("NO DECISION — --lr mode requires both --lr015 and --lr04")
        return 2
    p015 = validate_tsv(a.lr015, UN_TRIPLE, a.news, a.expect_seeds, label="lr_scale 0.15")
    if p015 is None:
        return 2
    p04 = validate_tsv(a.lr04, UN_TRIPLE, a.news, a.expect_seeds, label="lr_scale 0.4")
    if p04 is None:
        return 2
    r015, raw015, b015 = p015
    r04, raw04, b04 = p04

    p1 = None
    if a.lr1 is not None:
        p1 = validate_tsv(a.lr1, UN_TRIPLE, a.news, a.expect_seeds, label="lr_scale 1.0")
        if p1 is None:
            return 2

    extra_ts = [t.strip() for t in a.indomain.split(",") if t.strip()]
    for tag, rr, bb in (("lr_scale 0.15", r015, b015), ("lr_scale 0.4", r04, b04)):
        extra_present = sorted({ts for c in UN_TRIPLE for ts in rr[c] if ts != a.news and ts not in extra_ts})
        print(f"\n=== E0.6-LR: {tag} ===")
        print_table(rr, UN_TRIPLE, [a.news] + extra_ts + extra_present, bb)

    q1_015 = contrast(r015["ft_un_div"][a.news], r015["ft_un_rep"][a.news])
    q2_015 = contrast(r015["ft_un_random"][a.news], r015["ft_un_div"][a.news])
    q1_04 = contrast(r04["ft_un_div"][a.news], r04["ft_un_rep"][a.news])
    q2_04 = contrast(r04["ft_un_random"][a.news], r04["ft_un_div"][a.news])

    print(f"\nCONTRASTS ({a.news}; E0.5 rule, no correction; four contrasts reported together):")
    show("Q1(0.15) = ft_un_div - ft_un_rep", q1_015)
    show("Q2(0.15) = ft_un_random - ft_un_div", q2_015)
    show("Q1(0.4)  = ft_un_div - ft_un_rep", q1_04)
    show("Q2(0.4)  = ft_un_random - ft_un_div", q2_04)

    lr_specs = (("Q1", "ft_un_div", "ft_un_rep"), ("Q2", "ft_un_random", "ft_un_div"))
    if a.logdir015:
        print("\n[lr_scale 0.15]", end="")
        print_dev_curves(a.logdir015, lr_specs, UN_TRIPLE, raw015)
    if a.logdir04:
        print("\n[lr_scale 0.4]", end="")
        print_dev_curves(a.logdir04, lr_specs, UN_TRIPLE, raw04)

    print("\nTOKENS (the arms are matched in sentence pairs seen, not in tokens):")
    tok015, how015 = applied(a.lr015, a.logdir015, UN_TRIPLE, raw015)
    tok04, how04 = applied(a.lr04, a.logdir04, UN_TRIPLE, raw04)
    n_q1_015 = token_pair("Q1(0.15)", "ft_un_div", "ft_un_rep", q1_015, tok015, how015, a.logdir015, raw015)
    n_q2_015 = token_pair("Q2(0.15)", "ft_un_random", "ft_un_div", q2_015, tok015, how015, a.logdir015, raw015)
    n_q1_04 = token_pair("Q1(0.4)", "ft_un_div", "ft_un_rep", q1_04, tok04, how04, a.logdir04, raw04)
    n_q2_04 = token_pair("Q2(0.4)", "ft_un_random", "ft_un_div", q2_04, tok04, how04, a.logdir04, raw04)

    undef = [lbl for lbl, c in (
        ("Q1(0.15)", q1_015), ("Q2(0.15)", q2_015), ("Q1(0.4)", q1_04), ("Q2(0.4)", q2_04)
    ) if c is None]
    if undef:
        print("\nNO DECISION — Welch undefined in: " + ", ".join(undef))
        return 2

    st_q1_015, st_q1_04 = outcome_state(q1_015), outcome_state(q1_04)
    st_q2_015, st_q2_04 = outcome_state(q2_015), outcome_state(q2_04)

    print("\nPRE-STATED OUTCOMES (E0.6-LR, decisions_brief.md):")
    # Four Q1 outcomes
    if st_q1_015 == "NEG" or st_q1_04 == "NEG":
        rev_parts = []
        if st_q1_015 == "NEG":
            rev_parts.append(f"0.15 (ft_un_rep above ft_un_div by {-q1_015['gap']:.2f} BLEU)")
        if st_q1_04 == "NEG":
            rev_parts.append(f"0.4 (ft_un_rep above ft_un_div by {-q1_04['gap']:.2f} BLEU)")
        other = []
        if st_q1_015 != "NEG":
            other.append(f"at 0.15: {'detected' if st_q1_015 == 'POS' else 'not detected'} "
                         f"(gap {q1_015['gap']:+.2f}, bound {q1_015['bound']:.2f} BLEU)")
        if st_q1_04 != "NEG":
            other.append(f"at 0.4: {'detected' if st_q1_04 == 'POS' else 'not detected'} "
                         f"(gap {q1_04['gap']:+.2f}, bound {q1_04['bound']:.2f} BLEU)")
        extra_s = ("; " + "; ".join(other)) if other else ""
        print(f"Q1 — REVERSED at {' and '.join(rev_parts)}: reported by direction alone{extra_s}."
              f"{n_q1_015}{n_q1_04}")
    elif st_q1_015 == "POS":
        s04 = (f"detected ({q1_04['gap']:+.2f} BLEU)" if st_q1_04 == "POS"
               else f"not detected (gap {q1_04['gap']:+.2f}, bound {q1_04['bound']:.2f} BLEU)")
        print(f"Q1 — DETECTED AT 0.15 ({q1_015['gap']:+.2f} BLEU; at 0.4: {s04}): "
              f"the repetitive half's cost is not confined to an aggressive rate.{n_q1_015}{n_q1_04}")
    elif st_q1_04 == "POS":
        print(f"Q1 — DETECTED AT 0.4 BUT NOT AT 0.15 ({q1_04['gap']:+.2f} BLEU at 0.4; "
              f"at 0.15 gap {q1_015['gap']:+.2f} BLEU, bound {q1_015['bound']:.2f} BLEU): "
              f"the cost is established down to lr_scale 0.4; at 0.15 it is not detected, with its "
              f"bound; the paper's scope statement says so.{n_q1_015}{n_q1_04}")
    else:
        print(f"Q1 — DETECTED AT NEITHER (at 0.15 gap {q1_015['gap']:+.2f} BLEU, bound {q1_015['bound']:.2f} BLEU; "
              f"at 0.4 gap {q1_04['gap']:+.2f} BLEU, bound {q1_04['bound']:.2f} BLEU): "
              f"the result stands for lr_scale 1.0 only, and the abstract says so. "
              f"A null is never read as a finding.{n_q1_015}{n_q1_04}")

    # Q2 at each rate
    for r_lbl, c_obj, st_obj, note in (
        ("0.15", q2_015, st_q2_015, n_q2_015),
        ("0.4", q2_04, st_q2_04, n_q2_04),
    ):
        if st_obj == "POS":
            print(f"Q2({r_lbl}) — DETECTED: ft_un_random is above ft_un_div by {c_obj['gap']:.2f} BLEU; "
                  f"no reading beyond E0.5's.{note}")
        elif st_obj == "NULL":
            print(f"Q2({r_lbl}) — NOT DETECTED: gap {c_obj['gap']:+.2f} BLEU "
                  f"(bound {c_obj['bound']:.2f} BLEU); no reading beyond E0.5's. "
                  f"A null is never read as a finding.{note}")
        else:
            print(f"Q2({r_lbl}) — REVERSED: ft_un_div is above ft_un_random by {-c_obj['gap']:.2f} BLEU; "
                  f"reported by direction alone; no reading beyond E0.5's.{note}")

    # Descriptive three-point table (no test)
    print(f"\nDESCRIPTIVE THREE-POINT TABLE ({a.news}; descriptive only, no test; "
          f"a null is never read as a finding):")
    print(f"  {'lr_scale':<8s}  {'base':>6s}  {'ft_un_div (Δbase)':>20s}  "
          f"{'ft_un_rep (Δbase)':>20s}  {'ft_un_random (Δbase)':>20s}  {'Q1':>7s}  {'Q2':>7s}")
    print("  " + "-" * 96)

    def fmt_row(rate_s: str, rr, bb):
        b = bb[a.news]
        m_div, _ = mean_sd(rr["ft_un_div"][a.news])
        m_rep, _ = mean_sd(rr["ft_un_rep"][a.news])
        m_rnd, _ = mean_sd(rr["ft_un_random"][a.news])
        c_div = f"{m_div:6.2f} ({m_div - b:+6.2f})"
        c_rep = f"{m_rep:6.2f} ({m_rep - b:+6.2f})"
        c_rnd = f"{m_rnd:6.2f} ({m_rnd - b:+6.2f})"
        print(f"  {rate_s:<8s}  {b:6.2f}  {c_div:>20s}  {c_rep:>20s}  {c_rnd:>20s}  "
              f"{m_div - m_rep:+7.2f}  {m_rnd - m_div:+7.2f}")

    fmt_row("0.15", r015, b015)
    fmt_row("0.4", r04, b04)
    if p1 is not None:
        r1, _, b1 = p1
        fmt_row("1.0*", r1, b1)
        print("  * lr_scale 1.0 row is E0.6's bridges Q1' and Q2' from the same rental (descriptive).")
    else:
        print("  1.0       not provided (pass --lr1 <e06_probe.tsv> to include E0.6's bridges Q1'/Q2')")

    print("E0.6-LR is its own section; it is not part of E0.6's contrasts and changes none of E0.6's readings.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lr", action="store_true", help="E0.6-LR mode (requires --lr015 and --lr04)")
    ap.add_argument("--results", type=Path, help="E0.6 results TSV (e06_probe.tsv)")
    ap.add_argument("--logdir", type=Path, help="E0.6 training logs directory")
    ap.add_argument("--lr015", type=Path, help="E0.6-LR results TSV at lr_scale 0.15")
    ap.add_argument("--lr04", type=Path, help="E0.6-LR results TSV at lr_scale 0.4")
    ap.add_argument("--lr1", type=Path, help="optional E0.6 results TSV at lr_scale 1.0 (for 3-point table)")
    ap.add_argument("--logdir015", type=Path, help="optional training logs for lr_scale 0.15")
    ap.add_argument("--logdir04", type=Path, help="optional training logs for lr_scale 0.4")
    ap.add_argument("--news", default="newstest2014")
    ap.add_argument("--indomain", default="heldout_un",
                    help="secondary test set(s), reported only and never decisive")
    ap.add_argument("--expect-seeds", type=int, default=5,
                    help="registered seed count per set (default 5)")
    a = ap.parse_args(argv)

    if a.lr:
        return report_e06_lr(a)
    if a.results is None:
        print("NO DECISION — pass --results <e06_probe.tsv> (or --lr --lr015 ... --lr04 ...)")
        return 2
    return report_e06(a)


if __name__ == "__main__":
    raise SystemExit(main())
