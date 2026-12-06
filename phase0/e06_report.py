#!/usr/bin/env python3
"""E0.6 and E0.6-LR — apply the pre-stated outcomes of the registered design.

Written before the runs, following phase0/e05_report.py: the contrasts, rule,
gating, and outcome readings are fixed in phase0/prereg_drafts.md, sections E0.6
and E0.6-LR (phase0/e06_decisions.json) so the numbers cannot choose the story.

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
      [--logdir logs/phase0_e06] [--expect-seeds 5] [--seeds 42,1,2,3,4]

E0.6-LR MODE (--lr):
  python phase0/e06_report.py --lr \\
      --lr015 results/e06lr015_probe.tsv --lr04 results/e06lr04_probe.tsv \\
      [--lr1 results/e06_probe.tsv] [--logdir015 ...] [--logdir04 ...] \\
      [--expect-seeds 5] [--seeds 42,1,2,3,4]

FAIL-CLOSED: missing files, malformed rows, duplicate aliases/seeds, unexpected
conditions, missing sets, wrong seed count or seed ids, wrong meta lr_scale,
missing/multiple baseline rows, mismatched log/count counts, or undefined Welch on
any deciding contrast -> prints NO DECISION and exits 2. Exit 0 means every
registered outcome was decided and named.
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
REGISTERED_SEEDS = ("42", "1", "2", "3", "4")


class RefusalError(ValueError):
    """Raised when log or token-count checks refuse the input directory or metadata."""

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


def read_results_full(
    path: Path,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, str], dict[str, dict[str, list[str]]]]:
    """Parse a 4-column results TSV (condition seed testset bleu).
    Returns ({canonical_cond: {testset: [bleu, ...]}}, {canonical_cond: raw_name},
             {canonical_cond: {testset: [seed, ...]}}).
    Raises ValueError on malformed lines, duplicate aliases, or duplicate seeds."""
    res: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    seeds_map: dict[str, dict[str, list[str]]] = collections.defaultdict(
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
        seeds_map[canon][testset].append(seed)
    return (
        {k: dict(v) for k, v in res.items()},
        raw_names,
        {k: dict(v) for k, v in seeds_map.items()},
    )


def read_results(path: Path) -> tuple[dict[str, dict[str, list[float]]], dict[str, str]]:
    """Parse a 4-column results TSV (condition seed testset bleu).
    Returns ({canonical_cond: {testset: [bleu, ...]}}, {canonical_cond: raw_name}).
    Raises ValueError on malformed lines, duplicate aliases, or duplicate seeds."""
    res, raw_names, _ = read_results_full(path)
    return res, raw_names


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values over the given contrast->p mapping.

    Sorted ascending p_(0) <= ... <= p_(m-1):
        adj_(i) = min(1.0, max_{0 <= j <= i} (m - j) * p_(j)).
    Ties receive identical adjusted p-values regardless of tie-break order.
    Reported only; decides nothing (Decision 9).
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


def find_logs(logdir: Path | None, canon: str, raw_map: dict[str, str] | None = None,
              lr_tag: str = "1") -> list[Path]:
    if not logdir or not logdir.exists():
        return []
    found: dict[Path, None] = {}
    for cand in alias_candidates(canon, raw_map):
        for p in sorted(logdir.glob(f"{cand}_lr{lr_tag}_s*_st2.log")):
            found[p] = None
    return sorted(found)


def applied_tokens_from_logs(logdir: Path | None, canon: str,
                             raw_map: dict[str, str] | None = None,
                             lr_tag: str = "1") -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for f in find_logs(logdir, canon, raw_map, lr_tag=lr_tag):
        matches = TOK_RE.findall(f.read_text(encoding="utf-8", errors="replace"))
        out[f.name] = float(matches[-1]) if matches else None
    return out


def applied(results: Path, logdir: Path | None, names: tuple[str, ...],
            raw_map: dict[str, str] | None = None, lr_tag: str = "1",
            expect_seeds: int = 5) -> tuple[dict[str, float], str]:
    """-> ({canonical_set: mean applied target tokens}, how).
    Exact counts from <results>.meta.json; 4-decimal log lines only as fallback.
    Raises RefusalError when exact counts or logs are found for a set with a count != expect_seeds."""
    meta = results.with_suffix(".meta.json")
    try:
        meta_obj = json.loads(meta.read_text(encoding="utf-8"))
        budget = meta_obj.get("budget", {}) if isinstance(meta_obj, dict) else {}
    except (OSError, ValueError):
        budget = {}
    if not isinstance(budget, dict):
        budget = {}
    exact_vals: dict[str, list[float]] = {}
    for nm in names:
        cands = set(alias_candidates(nm, raw_map))
        vals = [
            float(v.get("applied_target_tokens"))
            for k, v in budget.items()
            if k.rsplit(" ", 1)[0] in cands
            and isinstance(v, dict)
            and isinstance(v.get("applied_target_tokens"), (int, float))
            and not isinstance(v.get("applied_target_tokens"), bool)
            and math.isfinite(v.get("applied_target_tokens"))
            and v.get("applied_target_tokens") > 0
        ]
        if vals:
            exact_vals[nm] = vals
    if exact_vals:
        means: dict[str, float] = {}
        for nm in names:
            vals = exact_vals.get(nm, [])
            if len(vals) != expect_seeds:
                raise RefusalError(
                    f"exact token counts for {nm}: found {len(vals)}, expected {expect_seeds}"
                )
            means[nm] = sum(vals) / len(vals)
        return means, "exact counts"
    means = {}
    if logdir and logdir.exists():
        for nm in names:
            logs = find_logs(logdir, nm, raw_map, lr_tag=lr_tag)
            if not logs:
                continue
            if len(logs) != expect_seeds:
                raise RefusalError(
                    f"training logs for {nm} (lr={lr_tag}): found {len(logs)}, expected {expect_seeds}"
                )
            vals = [v for v in applied_tokens_from_logs(logdir, nm, raw_map, lr_tag=lr_tag).values()
                    if v is not None]
            if vals and len(vals) != expect_seeds:
                raise RefusalError(
                    f"Tok(applied) log entries for {nm} (lr={lr_tag}): found {len(vals)}, expected {expect_seeds}"
                )
            if len(vals) == expect_seeds:
                means[nm] = 1e9 * sum(vals) / len(vals)
    return means, "training logs, 4 decimals: rounding alone is about 0.14 points"


def late_slope(logdir: Path | None, canon: str, raw_map: dict[str, str] | None = None,
               lr_tag: str = "1", expect_seeds: int = 5):
    """Mean dev-BLEU change per step over the second half of fine-tuning, and span."""
    logs = find_logs(logdir, canon, raw_map, lr_tag=lr_tag)
    if not logs:
        return None
    if len(logs) != expect_seeds:
        raise RefusalError(
            f"training logs for {canon} (lr={lr_tag}): found {len(logs)}, expected {expect_seeds}"
        )
    slopes, spans = [], []
    for f in logs:
        by_step: dict[int, float] = {}
        for s, b in EVAL_RE.findall(f.read_text(encoding="utf-8", errors="replace")):
            by_step[int(s.replace(",", ""))] = float(b)
        pts = sorted(by_step.items())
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
    if len(slopes) != expect_seeds:
        raise RefusalError(
            f"dev-BLEU traces for {canon} (lr={lr_tag}): found {len(slopes)}, expected {expect_seeds}"
        )
    return sum(slopes) / len(slopes), sum(spans) / len(spans)


def token_pair(label: str, a: str, b: str, c: dict | None, tok: dict[str, float], how: str,
               logdir: Path | None, raw_map: dict[str, str] | None = None,
               lr_tag: str = "1", expect_seeds: int = 5) -> str:
    if a not in tok or b not in tok:
        print(f"  tokens applied, {label}: NOT REPORTED — no counts in the results meta and none in the logs")
        return f" [tokens applied ({label}) not reported]"
    ta, tb = tok[a], tok[b]
    imb = abs(ta - tb) / ((ta + tb) / 2)
    more = a if ta > tb else b
    over = imb > THRESHOLD
    print(f"  tokens applied, {label} ({how}): {a} {ta / 1e6:.3f}M vs {b} {tb / 1e6:.3f}M — "
          f"{imb * 100:.2f}% more for {more} "
          + ("(ABOVE the 2% the protocol set)" if over else "(within the 2% the protocol set)"))
    sl = [late_slope(logdir, x, raw_map, lr_tag=lr_tag, expect_seeds=expect_seeds) for x in (a, b)]
    if any(s is None for s in sl) or c is None:
        print("      its effect is NOT BOUNDED: no dev-BLEU trace in the training logs")
        return f" [token imbalance ({label}) not bounded]" if imb > 0 else ""
    steep = max(abs(sl[0][0]), abs(sl[1][0]))
    span = max(sl[0][1], sl[1][1])
    bound = imb * span * steep
    qualifies = bound > c["noise"]
    print(f"      worth at most {bound:.3f} BLEU: {imb * 100:.2f}% of {span:,.0f} steps at the steeper late "
          f"dev slope ({steep * 1000:.4f} BLEU per 1,000 steps); noise floor {c['noise']:.2f} -> "
          + ("QUALIFIES the outcome" if qualifies else "immaterial"))
    return (f" [QUALIFIED ({label}): the token imbalance could be worth {bound:.2f} BLEU, above the noise floor]"
            if qualifies else "")


def dev_bleu_curves(logdir: Path | None, names: tuple[str, ...],
                    raw_map: dict[str, str] | None = None,
                    lr_tag: str = "1", expect_seeds: int = 5) -> dict[str, dict[int, float]]:
    """Per-condition mean Valid BLEU at each logged step across available run logs."""
    curves: dict[str, dict[int, float]] = {}
    if not logdir or not logdir.exists():
        return curves
    for nm in names:
        logs = find_logs(logdir, nm, raw_map, lr_tag=lr_tag)
        if not logs:
            continue
        if len(logs) != expect_seeds:
            raise RefusalError(
                f"training logs for {nm} (lr={lr_tag}): found {len(logs)}, expected {expect_seeds}"
            )
        by_step: dict[int, list[float]] = collections.defaultdict(list)
        for f in logs:
            seen_in_file: dict[int, float] = {}
            for s, b in EVAL_RE.findall(f.read_text(encoding="utf-8", errors="replace")):
                seen_in_file[int(s.replace(",", ""))] = float(b)
            for step, val in seen_in_file.items():
                by_step[step].append(val)
        if by_step:
            curves[nm] = {step: sum(vs) / len(vs) for step, vs in sorted(by_step.items())}
    return curves


def print_dev_curves(logdir: Path | None, specs: tuple[tuple[str, str, str], ...],
                     names: tuple[str, ...], raw_map: dict[str, str] | None = None,
                     lr_tag: str = "1", expect_seeds: int = 5) -> None:
    print("\nDEV-BLEU CURVE (intermediate trainer dev evaluations; reported and deciding nothing):")
    curves = dev_bleu_curves(logdir, names, raw_map, lr_tag=lr_tag, expect_seeds=expect_seeds)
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


def parse_seeds_arg(seeds_arg: str | None, expect_seeds: int) -> tuple[str, ...] | None:
    if seeds_arg is None:
        return None
    parts = [s.strip() for s in seeds_arg.split(",") if s.strip()]
    if not parts or len(set(parts)) != len(parts):
        raise ValueError(f"--seeds must be a non-empty comma list of distinct seed ids, got {seeds_arg!r}")
    if len(parts) != expect_seeds:
        raise ValueError(
            f"--seeds lists {len(parts)} seed id(s), which disagrees with --expect-seeds {expect_seeds}"
        )
    return tuple(parts)


def validate_tsv(
    path: Path,
    need_sets: tuple[str, ...],
    news: str,
    expect_seeds: int,
    label: str = "",
    allow_sets: tuple[str, ...] | None = None,
    expect_lr: float | None = None,
    expect_seed_ids: tuple[str, ...] | None = None,
):
    prefix = f"{label}: " if label else ""
    if not path.exists():
        print(f"NO DECISION — {prefix}no results file at {path}")
        return None
    try:
        r, raw_map, seeds_map = read_results_full(path)
    except (OSError, ValueError) as exc:
        print(f"NO DECISION — {prefix}bad results file: {exc}")
        return None
    if expect_lr is not None:
        meta_path = path.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"NO DECISION — {prefix}bad meta file {meta_path}: {exc}")
                return None
            if not isinstance(meta, dict):
                print(f"NO DECISION — {prefix}bad meta file {meta_path}: expected JSON object")
                return None
            if "lr_scale" in meta and meta["lr_scale"] is not None:
                raw_lr = meta["lr_scale"]
                if isinstance(raw_lr, bool):
                    print(f"NO DECISION — {prefix}{meta_path.name} has non-numeric lr_scale={raw_lr!r}")
                    return None
                try:
                    got_lr = float(raw_lr)
                except (TypeError, ValueError):
                    print(f"NO DECISION — {prefix}{meta_path.name} has non-numeric lr_scale={raw_lr!r}")
                    return None
                if not math.isfinite(got_lr) or not math.isclose(got_lr, float(expect_lr), rel_tol=1e-9, abs_tol=1e-12):
                    print(f"NO DECISION — {prefix}{meta_path.name} records lr_scale={raw_lr!r}, "
                          f"expected {expect_lr:g}")
                    return None
    allowed = set(allow_sets if allow_sets is not None else need_sets) | {"baseline"}
    extra = sorted(set(r) - allowed)
    if extra:
        print(f"NO DECISION — {prefix}unexpected condition(s) outside allowed sets: {', '.join(extra)}")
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
    present_ts = sorted({ts for c in need_sets for ts in r[c]})
    for ts in present_ts:
        if ts == news:
            continue
        miss_ts = [c for c in need_sets if ts not in r[c]]
        if miss_ts:
            print(f"NO DECISION — {prefix}no {ts} rows for: {', '.join(miss_ts)}")
            return None
        wrong_ts = [f"{c} ({len(r[c][ts])} of {expect_seeds})" for c in need_sets
                    if len(r[c][ts]) != expect_seeds]
        if wrong_ts:
            print(f"NO DECISION — {prefix}wrong seed count on {ts}: {', '.join(wrong_ts)}")
            return None
    want_seeds = (
        set(expect_seed_ids) if expect_seed_ids is not None
        else (set(REGISTERED_SEEDS) if expect_seeds == 5 else None)
    )
    ref_seeds = want_seeds if want_seeds is not None else set(seeds_map[need_sets[0]][news])
    for ts in present_ts:
        bad_seeds = [
            f"{c} ({','.join(sorted(seeds_map[c][ts]))})"
            for c in need_sets
            if set(seeds_map[c][ts]) != ref_seeds
        ]
        if bad_seeds:
            if want_seeds is not None:
                exp_s = ",".join(expect_seed_ids if expect_seed_ids is not None else REGISTERED_SEEDS)
                print(f"NO DECISION — {prefix}unexpected seed ids on {ts} (expected {exp_s}): "
                      + ", ".join(bad_seeds))
            else:
                print(f"NO DECISION — {prefix}mismatched seed ids across sets on {ts} "
                      f"(expected {','.join(sorted(ref_seeds))}): " + ", ".join(bad_seeds))
            return None
    if "baseline" in r:
        bad_base = [f"{ts} ({len(v)} rows)" for ts, v in sorted(r["baseline"].items()) if len(v) != 1]
        if bad_base:
            print(f"NO DECISION — {prefix}baseline must have exactly 1 row per test set: {', '.join(bad_base)}")
            return None
    base = {ts: v[0] for ts, v in r["baseline"].items()} if "baseline" in r else {}
    if news not in base:
        print(f"NO DECISION — {prefix}no baseline row on {news}")
        return None
    return r, raw_map, base


def report_e06(a) -> int:
    try:
        seed_ids = parse_seeds_arg(a.seeds, a.expect_seeds)
    except ValueError as exc:
        print(f"NO DECISION — {exc}")
        return 2
    parsed = validate_tsv(
        a.results, SETS, a.news, a.expect_seeds,
        expect_lr=1.0, expect_seed_ids=seed_ids,
    )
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
          "C1-beyond-duplicates, C1-beyond-both, V); reported only and decides nothing (Decision 9).")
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
                          f"Subword coverage, in-domain coverage and genre or style all remain open.")
                else:
                    print("      no in-domain reading offered for this outcome.")
                show("heldout_un: R0 - A_narrow (verdict and bound only, no reading)", ho_n)

    try:
        print_dev_curves(a.logdir, ALL_SPECS, SETS, raw_map, lr_tag="1", expect_seeds=a.expect_seeds)
        tok, how = applied(a.results, a.logdir, SETS, raw_map, lr_tag="1", expect_seeds=a.expect_seeds)
        print("\nTOKENS (the arms are matched in sentence pairs seen, not in tokens):")
        notes: dict[str, str] = {}
        for label, ca, cb in ALL_SPECS:
            notes[label] = token_pair(
                label, ca, cb, cs[label], tok, how, a.logdir, raw_map,
                lr_tag="1", expect_seeds=a.expect_seeds,
            )
    except RefusalError as exc:
        print(f"\nNO DECISION — {exc}")
        return 2

    undef = [label for label, _, _ in ALL_SPECS if cs[label] is None]
    if undef:
        print("\nNO DECISION — Welch undefined in: " + ", ".join(undef)
              + " (zero seed variance on both sides, or too few seeds)")
        return 2

    # ---- Pre-stated outcomes (phase0/prereg_drafts.md, section E0.6; phase0/e06_decisions.json) ----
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

    print("\nPRE-STATED OUTCOMES (phase0/prereg_drafts.md, section E0.6; phase0/e06_decisions.json):")

    # Bridges
    nq1, nq2 = notes["Q1'"], notes["Q2'"]
    if q1_holds:
        print(f"Q1' — REPLICATES E0.5: ft_un_div is above ft_un_rep by {q1['gap']:.2f} BLEU "
              f"(never pooled with E0.5's numbers).{nq1}")
    elif st_q1 == "NEG":
        print(f"Q1' — REVERSED (does not replicate E0.5): ft_un_rep is above ft_un_div by "
              f"{-q1['gap']:.2f} BLEU (reported by direction alone). The C1 contrasts "
              f"(C1-beyond-coverage, C1-beyond-duplicates, C1-beyond-both) are reported by "
              f"their verdict labels alone (YES, NOT DETECTED with its bound, or REVERSED) "
              f"and no reading is offered.{nq1}")
    else:
        print(f"Q1' — NOT DETECTED (does not replicate E0.5): gap {q1['gap']:+.2f} BLEU "
              f"(bound {q1['bound']:.2f} BLEU). The C1 contrasts (C1-beyond-coverage, "
              f"C1-beyond-duplicates, C1-beyond-both) are reported by their verdict labels "
              f"alone (YES, NOT DETECTED with its bound, or REVERSED) and no reading is "
              f"offered.{nq1}")

    if q2_holds:
        print(f"Q2' — REPLICATES E0.5: ft_un_random is above ft_un_div by {q2['gap']:.2f} BLEU "
              f"(never pooled with E0.5's numbers).{nq2}")
    elif st_q2 == "NEG":
        print(f"Q2' — REVERSED (does not replicate E0.5): ft_un_div is above ft_un_random by "
              f"{-q2['gap']:.2f} BLEU (reported by direction alone). N and S are reported by "
              f"their letters alone: no Joint reading (not even as a division of P) and no "
              f"reading about the cause of E0.5's Q2.{nq2}")
    else:
        print(f"Q2' — NOT DETECTED (does not replicate E0.5): gap {q2['gap']:+.2f} BLEU "
              f"(bound {q2['bound']:.2f} BLEU). N and S are reported by their letters alone: "
              f"no Joint reading (not even as a division of P) and no reading about the cause "
              f"of E0.5's Q2.{nq2}")

    # Precondition P
    if p_holds:
        print(f"P — HOLDS (detected): R0 is above ft_un_div by {p['gap']:.2f} BLEU; "
              f"there is a gap to divide.{notes['P']}")
    elif st_p == "NEG":
        print(f"P — REVERSED: ft_un_div is above R0 by {-p['gap']:.2f} BLEU (reported by "
              f"direction alone). N and S are reported by their letters alone and no reading "
              f"of N or S is offered: there is no gap to divide.{notes['P']}")
    else:
        print(f"P — NOT DETECTED: gap {p['gap']:+.2f} BLEU (bound {p['bound']:.2f} BLEU). N and S are "
              f"reported by their letters alone and no reading of N or S is offered: there is "
              f"no gap to divide.{notes['P']}")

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
                "missing, and what else the caps and that matching change, are not tested."
                if n_full_gap else
                "The capped set has a detected cost; the rest of P gets no reading from N, and "
                "no share wording is used."
            )
            print(f"N — {sub}: A_narrow is below R0 by {cn['gap']:.2f} BLEU "
                  f"(95% Welch CI [{n_ci_lo:.2f}, {n_ci_hi:.2f}], observed P = {p['gap']:.2f}; "
                  f"Holm p = {holm['N']:.3f}, decides nothing). The vocabulary-capped random set "
                  f"costs news BLEU: narrower vocabulary, plus whatever else the caps and the "
                  f"nearest-neighbour rarest-word matching change. Its measured QE, literalness "
                  f"and genre stay at the random level, but its French recurs somewhat more than "
                  f"R0's (N1: 4-gram recurrence 0.3744 against 0.3538) and it holds more top-band "
                  f"rows than R0 (11.7% against 9.1%). Narrowness is therefore a candidate part of "
                  f"the gap P; this does not show it is the top band's mechanism (A_narrow lacks "
                  f"different words from the diverse half and is matched on \\w+ types rather than "
                  f"the pieces the model sees). This is consistent with Saunders & DeNeefe and is "
                  f"credited to them as the hypothesis. {tail}{notes['N']}")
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
                  f"source and French word-type counts: QE level, literal or formulaic French, "
                  f"genre, source short-n-gram recurrence (N1), pretraining exposure (38.3% against "
                  f"36.8% of sources), or subword coverage (A_narrow has 4.5% more source and 9.7% "
                  f"more target piece types than ft_un_div), which this design does not separate. "
                  f"This does not rule out narrowing: A_narrow matches the type count, not which "
                  f"words are missing, so S may partly absorb a vocabulary effect.{notes['S']}")
        elif s_letter == "S0":
            print(f"S — S0 (not detected): gap {cs_['gap']:+.2f} BLEU (bound {cs_['bound']:.2f} BLEU; "
                  f"Holm p = {holm['S']:.3f}, decides nothing). No reading.{notes['S']}")
        else:
            print(f"S — S- (reversed): ft_un_div is better than A_narrow by {-cs_['gap']:.2f} BLEU "
                  f"(Holm p = {holm['S']:.3f}, decides nothing). Reported by direction alone; no reading.{notes['S']}")

        # Joint reading (all 6 cases of phase0/prereg_drafts.md, section E0.6)
        if n_letter == "N-" or s_letter == "S-":
            print(f"JOINT (N, S) — no joint reading offered ({n_letter}, {s_letter}): each reversed "
                  f"contrast is reported by direction alone; the other is read by its own outcome above.")
        elif n_full_gap:
            print(f"JOINT (N, S) — N+ at the full gap and S0: the capped set's cost ({cn['gap']:.2f} BLEU) "
                  f"is consistent with the whole gap P ({p['gap']:.2f} BLEU); no remaining cost is "
                  f"detected (S bound {cs_['bound']:.2f} BLEU); which words are missing, and what else "
                  f"the caps and that matching change, are not tested.")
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
                  f"Holm p = {holm[lbl]:.3f}, decides nothing): reported by verdict label alone "
                  f"(bridge Q1' did not replicate E0.5); no reading is offered.{notes[lbl]}")
    else:
        if st_c1c == "POS":
            print(f"C1-beyond-coverage — YES: ft_un_rep is worse than div_narrow by {c1c['gap']:.2f} BLEU "
                  f"(Holm p = {holm['C1-beyond-coverage']:.3f}, decides nothing). The repetitive half is "
                  f"worse than a set with rep = 0 (no repeated source 8-gram) from the top band with the "
                  f"same size, length histogram, source and coverage (source word types and French word "
                  f"types at B = 6,500,000, within ±2% on both sides; Decision 1(b)). The repetitive half, "
                  f"with its exact duplicates and French-side features left free (and whatever choosing "
                  f"div_narrow's rows by their rarest word's frequency shifts), costs beyond that "
                  f"coverage measure, which answers objection 1 for that measure only. Subword coverage is "
                  f"not held fixed: div_narrow has 3.2% more source and 2.4% more target piece types than "
                  f"ft_un_rep (Decision 1), and the YES reading is stated for word-type counts with that "
                  f"residual printed beside it. It is not shown that repetition alone does; "
                  f"C1-beyond-duplicates addresses the duplicates.{notes['C1-beyond-coverage']}")
        elif st_c1c == "NULL":
            print(f"C1-beyond-coverage — NOT DETECTED: gap {c1c['gap']:+.2f} BLEU "
                  f"(bound {c1c['bound']:.2f} BLEU; Holm p = {holm['C1-beyond-coverage']:.3f}, decides "
                  f"nothing). E0.5's Q1 gap cannot be separated from coverage. C1 is then written as \"the "
                  f"repetitive half, which is also lexically narrower\", and coverage (Saunders & "
                  f"DeNeefe) is stated as an account this design cannot rule out; any text that reads "
                  f"Q1's gap as repetition rather than the bundle is corrected in phase0/README.md and "
                  f"wherever else it has been written.{notes['C1-beyond-coverage']}")
        else:
            print(f"C1-beyond-coverage — REVERSED: div_narrow is worse than ft_un_rep by "
                  f"{-c1c['gap']:.2f} BLEU (Holm p = {holm['C1-beyond-coverage']:.3f}, decides nothing). "
                  f"Reported by direction alone; no reading in terms of repetition, coverage or "
                  f"duplicates.{notes['C1-beyond-coverage']}")

        if st_c1d == "POS":
            print(f"C1-beyond-duplicates — YES: rep_dedup is worse than div_dd by {c1d['gap']:.2f} BLEU "
                  f"(Holm p = {holm['C1-beyond-duplicates']:.3f}, decides nothing). The repetitive side "
                  f"without its duplicate sources is still worse than a diverse set length-matched to it, "
                  f"with vocabulary and French-side features left free (25,256 against 33,098 source "
                  f"types). \"Just deduplicate\", in its exact form, does not remove the effect. "
                  f"Near-duplicates are not addressed (they are in W4).{notes['C1-beyond-duplicates']}")
        elif st_c1d == "NULL":
            print(f"C1-beyond-duplicates — NOT DETECTED: gap {c1d['gap']:+.2f} BLEU "
                  f"(bound {c1d['bound']:.2f} BLEU; Holm p = {holm['C1-beyond-duplicates']:.3f}, decides "
                  f"nothing). Repetition's cost cannot be shown once exact duplicate sources are removed; "
                  f"this does not show that deduplication suffices (remedies are the plan's W4)."
                  f"{notes['C1-beyond-duplicates']}")
        else:
            print(f"C1-beyond-duplicates — REVERSED: div_dd is worse than rep_dedup by "
                  f"{-c1d['gap']:.2f} BLEU (Holm p = {holm['C1-beyond-duplicates']:.3f}, decides nothing). "
                  f"Reported by direction alone; no reading about repetition is offered."
                  f"{notes['C1-beyond-duplicates']}")

        if st_c1b == "POS":
            print(f"C1-beyond-both — YES: rep_dedup is worse than div_narrow_dd by {c1b['gap']:.2f} BLEU "
                  f"(Holm p = {holm['C1-beyond-both']:.3f}, decides nothing). The repetitive side without "
                  f"its duplicate sources is still worse than a diverse set of the same size, length "
                  f"histogram, source and coverage (source word types and French word types at "
                  f"B = 6,000,000, within ±2% on both sides; Decision 1(b)). It costs beyond exact "
                  f"duplicates and that coverage measure together, with French-side features and whatever "
                  f"rarest-word selection shifts left free. Subword coverage is not held fixed "
                  f"(div_narrow_dd has 2.9% more source and 2.3% more target piece types than rep_dedup; "
                  f"Decision 1), and the YES reading is stated for word-type counts with that residual "
                  f"printed beside it. It is not shown that repetition alone does.{notes['C1-beyond-both']}")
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

    # V (registered by Decision 18; gated by neither bridge)
    if st_v == "POS":
        if not q1_holds:
            if st_c1c == "NULL":
                c1c_side = f"NOT DETECTED (bound {c1c['bound']:.2f} BLEU; verdict label alone, Q1' failed)"
            else:
                c1c_side = f"{c1_word[st_c1c]} (verdict label alone, Q1' failed)"
        elif st_c1c == "POS":
            c1c_side = f"YES (ft_un_rep worse than div_narrow by {c1c['gap']:.2f} BLEU)"
        elif st_c1c == "NULL":
            c1c_side = f"NOT DETECTED (gap {c1c['gap']:+.2f} BLEU, bound {c1c['bound']:.2f} BLEU)"
        else:
            c1c_side = f"REVERSED (div_narrow worse than ft_un_rep by {-c1c['gap']:.2f} BLEU; reported by direction alone)"
        print(f"V — DETECTED: div_narrow is below ft_un_div by {cv['gap']:.2f} BLEU "
              f"(Holm p = {holm['V']:.3f}, decides nothing; gated by neither bridge). Narrowing the "
              f"non-repetitive half's vocabulary by rarest-word selection (which acts only on rows "
              f"under 36 tokens and may also shift genre or difficulty) cost BLEU. It does not show "
              f"that vocabulary size did. C1-beyond-coverage is reported beside it: {c1c_side}, "
              f"and neither account is called the leading one.{notes['V']}")
    elif st_v == "NULL":
        print(f"V — NOT DETECTED: gap {cv['gap']:+.2f} BLEU (bound {cv['bound']:.2f} BLEU; "
              f"Holm p = {holm['V']:.3f}, decides nothing). No reading.{notes['V']}")
    else:
        print(f"V — REVERSED: div_narrow is above ft_un_div by {-cv['gap']:.2f} BLEU "
              f"(Holm p = {holm['V']:.3f}, decides nothing). Reported by direction alone.{notes['V']}")

    print("E0.6 is an explanatory probe, not a gate.")
    return 0


def fmt_lr_q1_side(c_obj: dict, st_obj: str) -> str:
    if st_obj == "POS":
        return f"detected ({c_obj['gap']:+.2f} BLEU)"
    if st_obj == "NULL":
        return f"not detected (gap {c_obj['gap']:+.2f} BLEU, bound {c_obj['bound']:.2f} BLEU)"
    return f"reversed (ft_un_rep above ft_un_div by {-c_obj['gap']:.2f} BLEU; reported by direction alone)"


def report_e06_lr(a) -> int:
    try:
        seed_ids = parse_seeds_arg(a.seeds, a.expect_seeds)
    except ValueError as exc:
        print(f"NO DECISION — {exc}")
        return 2
    if not a.lr015 or not a.lr04:
        print("NO DECISION — --lr mode requires both --lr015 and --lr04")
        return 2
    same_path = a.lr015.resolve() == a.lr04.resolve()
    if not same_path and a.lr015.exists() and a.lr04.exists():
        try:
            same_path = a.lr015.samefile(a.lr04)
        except OSError:
            same_path = False
    if same_path:
        print(f"NO DECISION — --lr015 and --lr04 are the same file: {a.lr015}")
        return 2
    p015 = validate_tsv(
        a.lr015, UN_TRIPLE, a.news, a.expect_seeds,
        label="lr_scale 0.15", expect_lr=0.15, expect_seed_ids=seed_ids,
    )
    if p015 is None:
        return 2
    p04 = validate_tsv(
        a.lr04, UN_TRIPLE, a.news, a.expect_seeds,
        label="lr_scale 0.4", expect_lr=0.4, expect_seed_ids=seed_ids,
    )
    if p04 is None:
        return 2
    r015, raw015, b015 = p015
    r04, raw04, b04 = p04

    p1 = None
    if a.lr1 is not None:
        p1 = validate_tsv(
            a.lr1, UN_TRIPLE, a.news, a.expect_seeds,
            label="lr_scale 1.0", allow_sets=SETS, expect_lr=1.0, expect_seed_ids=seed_ids,
        )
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
    try:
        if a.logdir015:
            print("\n[lr_scale 0.15]", end="")
            print_dev_curves(a.logdir015, lr_specs, UN_TRIPLE, raw015, lr_tag="0.15", expect_seeds=a.expect_seeds)
        if a.logdir04:
            print("\n[lr_scale 0.4]", end="")
            print_dev_curves(a.logdir04, lr_specs, UN_TRIPLE, raw04, lr_tag="0.4", expect_seeds=a.expect_seeds)

        tok015, how015 = applied(a.lr015, a.logdir015, UN_TRIPLE, raw015, lr_tag="0.15", expect_seeds=a.expect_seeds)
        tok04, how04 = applied(a.lr04, a.logdir04, UN_TRIPLE, raw04, lr_tag="0.4", expect_seeds=a.expect_seeds)
        print("\nTOKENS (the arms are matched in sentence pairs seen, not in tokens):")
        n_q1_015 = token_pair("Q1(0.15)", "ft_un_div", "ft_un_rep", q1_015, tok015, how015,
                              a.logdir015, raw015, lr_tag="0.15", expect_seeds=a.expect_seeds)
        n_q2_015 = token_pair("Q2(0.15)", "ft_un_random", "ft_un_div", q2_015, tok015, how015,
                              a.logdir015, raw015, lr_tag="0.15", expect_seeds=a.expect_seeds)
        n_q1_04 = token_pair("Q1(0.4)", "ft_un_div", "ft_un_rep", q1_04, tok04, how04,
                             a.logdir04, raw04, lr_tag="0.4", expect_seeds=a.expect_seeds)
        n_q2_04 = token_pair("Q2(0.4)", "ft_un_random", "ft_un_div", q2_04, tok04, how04,
                             a.logdir04, raw04, lr_tag="0.4", expect_seeds=a.expect_seeds)
    except RefusalError as exc:
        print(f"\nNO DECISION — {exc}")
        return 2

    undef = [lbl for lbl, c in (
        ("Q1(0.15)", q1_015), ("Q2(0.15)", q2_015), ("Q1(0.4)", q1_04), ("Q2(0.4)", q2_04)
    ) if c is None]
    if undef:
        print("\nNO DECISION — Welch undefined in: " + ", ".join(undef))
        return 2

    st_q1_015, st_q1_04 = outcome_state(q1_015), outcome_state(q1_04)
    st_q2_015, st_q2_04 = outcome_state(q2_015), outcome_state(q2_04)

    print("\nPRE-STATED OUTCOMES (phase0/prereg_drafts.md, section E0.6-LR; phase0/e06_decisions.json):")
    # Three exhaustive Q1 branches across the nine (Q1(0.15), Q1(0.4)) combinations
    if st_q1_015 == "POS":
        s04 = fmt_lr_q1_side(q1_04, st_q1_04)
        print(f"Q1 — DETECTED AT 0.15 ({q1_015['gap']:+.2f} BLEU; Q1(0.4): {s04}): "
              f"the repetitive half's cost is not confined to an aggressive rate.{n_q1_015}{n_q1_04}")
    elif st_q1_04 == "POS":
        s015 = fmt_lr_q1_side(q1_015, st_q1_015)
        print(f"Q1 — DETECTED AT 0.4 BUT NOT AT 0.15 ({q1_04['gap']:+.2f} BLEU at 0.4): "
              f"the cost is established down to lr_scale 0.4; at 0.15 Q1 is {s015}; "
              f"the paper's scope statement says so.{n_q1_015}{n_q1_04}")
    else:
        s015 = fmt_lr_q1_side(q1_015, st_q1_015)
        s04 = fmt_lr_q1_side(q1_04, st_q1_04)
        null_note = " A null is never read as a finding." if "NULL" in (st_q1_015, st_q1_04) else ""
        print(f"Q1 — DETECTED AT NEITHER (Q1(0.15): {s015}; Q1(0.4): {s04}): "
              f"the result stands for lr_scale 1.0 only, and the abstract says so.{null_note}"
              f"{n_q1_015}{n_q1_04}")

    # Q2 at each rate separately
    for r_lbl, c_obj, st_obj, note in (
        ("0.15", q2_015, st_q2_015, n_q2_015),
        ("0.4", q2_04, st_q2_04, n_q2_04),
    ):
        if st_obj == "POS":
            print(f"Q2({r_lbl}) — DETECTED: ft_un_random is above ft_un_div by {c_obj['gap']:.2f} BLEU; "
                  f"no reading beyond E0.5's.{note}")
        elif st_obj == "NULL":
            print(f"Q2({r_lbl}) — NOT DETECTED: gap {c_obj['gap']:+.2f} BLEU "
                  f"(bound {c_obj['bound']:.2f} BLEU); no reading. "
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

    print("E0.6-LR is a scope check on learning rate, not a gate; it is not part of E0.6's contrasts, "
          "and neither experiment changes any of the other's readings.")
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
    ap.add_argument("--seeds", default=None,
                    help="optional comma-separated expected seed ids (default when --expect-seeds 5: 42,1,2,3,4)")
    a = ap.parse_args(argv)

    if a.lr:
        return report_e06_lr(a)
    if a.results is None:
        print("NO DECISION — pass --results <e06_probe.tsv> (or --lr --lr015 ... --lr04 ...)")
        return 2
    return report_e06(a)


if __name__ == "__main__":
    raise SystemExit(main())
