"""E0.6 descriptive additions N1 and N2 (phase0/e06_describe.py).

Every expected value in N1 and N2 is recomputed independently inside this suite
by plain, no-hashing Python code (sets and Counters of token tuples, math.log2)
so that any mismatch in tokenisation, hashing, row-vs-occurrence recurrence,
QE tie-breaking, <2-token handling, or sha256 verification fails loudly.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

WORD = re.compile(r"\w+", re.UNICODE)
N1_NS = (1, 2, 3, 4, 8)
PHRASE8 = "the general assembly adopted the resolution without a"   # 8 words


def write_lines(p: Path, lines: list[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(x + "\n" for x in lines), encoding="utf-8")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot_tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def ref_toks(s: str) -> list[str]:
    return [w.lower() for w in WORD.findall(s)]


def ref_n1_side(lines: list[str]) -> dict:
    """Plain, no-hashing reference for Addition N1 using Python tuples and sets."""
    rows = [ref_toks(ln) for ln in lines]
    uni = collections.Counter(w for t in rows for w in t)
    tot = sum(uni.values())
    if tot > 0:
        h_bits = -sum((c / tot) * math.log2(c / tot) for c in uni.values())
        if h_bits == 0.0:
            h_bits = 0.0
    else:
        h_bits = None

    ngrams = {}
    for n in N1_NS:
        per_row = [[tuple(t[j:j + n]) for j in range(len(t) - n + 1)] if len(t) >= n else [] for t in rows]
        all_grams = [g for rg in per_row for g in rg]
        n_occ = len(all_grams)
        n_types = len(set(all_grams))
        # Literal definition: occurrence in row i recurs iff the same n-gram also occurs in some row i2 != i.
        row_sets = [set(rg) for rg in per_row]
        n_rec = 0
        for i, rg in enumerate(per_row):
            for g in rg:
                if any(g in row_sets[i2] for i2 in range(len(per_row)) if i2 != i):
                    n_rec += 1
        ngrams[str(n)] = {
            "occurrences": n_occ,
            "types": n_types,
            "ttr": (n_types / n_occ) if n_occ else None,
            "recurring_occurrences": n_rec,
            "recurrence_share": (n_rec / n_occ) if n_occ else None,
        }
    return {
        "rows": len(lines),
        "tokens": tot,
        "types": len(uni),
        "unigram_entropy_bits": h_bits,
        "ngrams": ngrams,
    }


def ref_n2(
    en_lines: list[str],
    fr_lines: list[str],
    lab_lines: list[str],
    qe_rows: list[tuple[float, str, str]],
    band_sets: dict[str, list[int]],
) -> dict:
    """Plain, no-hashing reference for Addition N2 using Python tuples and sets."""
    n = len(en_lines)
    by_pair: dict[tuple[str, str], float] = {}
    for sc, x, y in qe_rows:
        prev = by_pair.get((x, y))
        by_pair[(x, y)] = sc if prev is None else max(prev, sc)
    qe = [by_pair[(x, y)] for x, y in zip(en_lines, fr_lines)]

    toks_list = [ref_toks(x) for x in en_lines]
    grams8 = [[tuple(t[j:j + 8]) for j in range(len(t) - 7)] if len(t) >= 8 else [] for t in toks_list]
    c8 = collections.Counter(g for rg in grams8 for g in rg)
    has_rep = [any(c8[g] > 1 for g in rg) for rg in grams8]

    # Highest QE first, ties broken by ascending file order.
    order = sorted(range(n), key=lambda i: (-qe[i], i))

    seen: set[tuple[str, str]] = set()
    flagged = [False] * n
    no_bigram = [False] * n
    for i in order:
        t = toks_list[i]
        if len(t) < 2:
            no_bigram[i] = True
            continue
        bgs = [(t[j], t[j + 1]) for j in range(len(t) - 1)]
        if all(bg in seen for bg in bgs):
            flagged[i] = True
        else:
            seen.update(bgs)

    def summ(idxs: list[int]) -> dict:
        rows = len(idxs)
        nf = sum(1 for i in idxs if flagged[i])
        nnb = sum(1 for i in idxs if no_bigram[i])
        nwb = rows - nnb
        return {
            "rows": rows,
            "flagged_rows": nf,
            "no_bigram_rows": nnb,
            "rows_with_bigram": nwb,
            "flagged_share": (nf / rows) if rows else None,
            "flagged_share_of_rows_with_bigram": (nf / nwb) if nwb else None,
            "no_bigram_share": (nnb / rows) if rows else None,
        }

    all_idx = list(range(n))
    return {
        "distinct_source_bigrams": len(seen),
        "band": summ(all_idx),
        "by_source": {
            "un": summ([i for i in all_idx if lab_lines[i] == "un"]),
            "non_un": summ([i for i in all_idx if lab_lines[i] != "un"]),
        },
        "by_rep": {
            "rep_gt_0": summ([i for i in all_idx if has_rep[i]]),
            "rep_eq_0": summ([i for i in all_idx if not has_rep[i]]),
        },
        "sets": {name: summ(idxs) for name, idxs in band_sets.items()},
    }


def close_opt(a, b, tol: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def n1_matches(got: dict, want: dict) -> tuple[bool, str]:
    for k in ("rows", "tokens", "types"):
        if got.get(k) != want[k]:
            return False, f"{k}: got {got.get(k)!r}, want {want[k]!r}"
    if not close_opt(got.get("unigram_entropy_bits"), want["unigram_entropy_bits"]):
        return False, f"unigram_entropy_bits: got {got.get('unigram_entropy_bits')!r}, want {want['unigram_entropy_bits']!r}"
    for n in N1_NS:
        sn = str(n)
        g = got.get("ngrams", {}).get(sn, {})
        w = want["ngrams"][sn]
        for k in ("occurrences", "types", "recurring_occurrences"):
            if g.get(k) != w[k]:
                return False, f"n={n} {k}: got {g.get(k)!r}, want {w[k]!r}"
        for k in ("ttr", "recurrence_share"):
            if not close_opt(g.get(k), w[k]):
                return False, f"n={n} {k}: got {g.get(k)!r}, want {w[k]!r}"
    return True, ""


def n2_group_matches(got: dict, want: dict) -> tuple[bool, str]:
    for k in ("rows", "flagged_rows", "no_bigram_rows", "rows_with_bigram"):
        if got.get(k) != want[k]:
            return False, f"{k}: got {got.get(k)!r}, want {want[k]!r}"
    for k in ("flagged_share", "flagged_share_of_rows_with_bigram", "no_bigram_share"):
        if not close_opt(got.get(k), want[k]):
            return False, f"{k}: got {got.get(k)!r}, want {want[k]!r}"
    return True, ""


def make_fixture(root: Path, *, dry: bool, record_qe: bool) -> dict:
    """Create a complete E0.6 fixture (S, Q, and finished production or dry-run build B).

    The 14 ft_topk rows and 6 ft_random rows exercise:
      - rows shorter than n (0, 1, 2, 3, and 7 tokens) and sets with all rows < 8 or 0 tokens;
      - an n-gram repeated inside one row only (does not recur in N1; still rep > 0 for 8-grams in N2);
      - an n-gram occurring multiple times in one row and once in another (all occurrences recur in N1);
      - single-type unigram entropy == 0.0 and empty-token entropy == None;
      - Unicode \\w+ and case-folding;
      - QE score ties resolved by file order (both flagging and non-flagging tie directions);
      - conflicting duplicate scores in qe.tsv resolved by taking the maximum;
      - rows under 2 tokens in N2 (both 0-token and 1-token, plus a set holding only a 1-token row);
      - UN ("un") vs non-UN ("europarl", "commoncrawl", uppercase "UN");
      - all six ft_topk sets plus three ft_random sets.
    """
    S = root / "src"
    B = root / ("dry_run" if dry else "build")
    Q = root / "v2_scored.tsv"

    # (source_label, qe_score, en, fr)
    topk_spec = [
        ("un",          0.950, f"{PHRASE8} vote today",                               "fr0 le vote"),
        ("un",          0.930, f"{PHRASE8} vote",                                     "fr1 le vote"),
        ("un",          0.910, "red fox jumps",                                       "fr2 renard"),
        ("europarl",    0.905, "blue bird",                                           "fr3 oiseau"),
        ("un",          0.908, "green tree",                                          "fr4 arbre"),
        ("un",          0.910, "red fox",                                             "fr5 renard"),
        ("europarl",    0.905, "blue bird flies",                                     "fr6 oiseau vole"),
        ("europarl",    0.908, "Green, TREE!",                                        "fr7 arbre"),
        ("un",          0.940, "w1 w2 w3 w4 w5 w6 w7 w8 w1 w2 w3 w4 w5 w6 w7 w8",     "fr8 intra"),
        ("un",          0.920, "fox",                                                 "fr9 seul"),
        ("commoncrawl", 0.900, "--- !!!",                                             "fr10 ponct"),
        ("un",          0.902, "a vote",                                              "fr11 vote"),
        ("UN",          0.901, "red fox",                                             "fr12 majuscule"),
        ("un",          0.925, "café été automne hiver printemps soleil lune étoile", "fr13 saison"),
    ]
    rand_spec = [
        ("un", "Alpha beta alpha beta",                "Café ÉTÉ café été"),
        ("un", "gamma delta",                          "été hiver"),
        ("un", "oui oui",                              "non"),
        ("un", "oui",                                  "non non"),
        ("un", "--- ...",                              "!!!"),
        ("un", "p1 p2 p3 p4 p5 p6 p7 p8 p9",           "q1 q2 q3 q4 q5 q6 q7 q8 q9"),
    ]

    topk_en = [x[2] for x in topk_spec]
    topk_fr = [x[3] for x in topk_spec]
    topk_lab = [x[0] for x in topk_spec]
    rand_en = [x[1] for x in rand_spec]
    rand_fr = [x[2] for x in rand_spec]
    rand_lab = [x[0] for x in rand_spec]

    write_lines(S / "ft_topk.en", topk_en)
    write_lines(S / "ft_topk.fr", topk_fr)
    write_lines(S / "ft_topk.source", topk_lab)
    write_lines(S / "ft_random.en", rand_en)
    write_lines(S / "ft_random.fr", rand_fr)
    write_lines(S / "ft_random.source", rand_lab)
    write_lines(S / "heldout_un.en", ["heldout en line"])
    write_lines(S / "heldout_un.fr", ["heldout fr line"])

    # qe.tsv includes an unrelated header-like line, unrelated corpus rows, and two conflicting
    # duplicate pairs (one lower-before-higher, one higher-before-lower) -> max score must win.
    qe_rows: list[tuple[float, str, str]] = [
        (0.800, topk_en[0], topk_fr[0]),   # lower duplicate before 0.950
        (0.999, "not in topk", "pas dans topk"),
    ] + [(sc, en, fr) for _, sc, en, fr in topk_spec] + [
        (0.700, topk_en[8], topk_fr[8]),   # lower duplicate after 0.940
        (0.950, topk_en[0], topk_fr[0]),   # exact duplicate (same score, not a conflict)
    ]
    qe_lines = ["score\ten\tfr"] + [f"{sc:.6f}\t{en}\t{fr}" for sc, en, fr in qe_rows]
    write_lines(Q, qe_lines)

    # Nine sets matching E0.6's file names and draft names (6 from ft_topk, 3 from ft_random).
    set_specs = [
        ("ft_un_div",           "ft_un_div",     "ft_topk",   [2, 4, 5, 9, 11, 13]),
        ("ft_un_rep",           "ft_un_rep",     "ft_topk",   [0, 1, 8]),
        ("ft_un_random",        "ft_un_random",  "ft_random", [0, 1, 5]),
        ("ft_un_r0",            "R0",            "ft_random", [2, 3]),
        ("ft_un_a_narrow",      "A_narrow",      "ft_random", [4]),
        ("ft_un_rep_dedup",     "rep_dedup",     "ft_topk",   [0, 1]),
        ("ft_un_div_dd",        "div_dd",        "ft_topk",   [4, 9]),
        ("ft_un_div_narrow",    "div_narrow",    "ft_topk",   [2, 5, 11]),
        ("ft_un_div_narrow_dd", "div_narrow_dd", "ft_topk",   [9]),
    ]

    B.mkdir(parents=True, exist_ok=True)
    (B / "index").mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    sha: dict[str, str] = {}
    sets_meta: dict[str, dict] = {}
    set_texts: dict[str, tuple[list[str], list[str]]] = {}
    band_sets: dict[str, list[int]] = {}

    for fname, draft, parent, idx in set_specs:
        src_pool = topk_en if parent == "ft_topk" else rand_en
        tgt_pool = topk_fr if parent == "ft_topk" else rand_fr
        en_s = [src_pool[i] for i in idx]
        fr_s = [tgt_pool[i] for i in idx]
        set_texts[fname] = (en_s, fr_s)
        if parent == "ft_topk":
            band_sets[fname] = list(idx)
        write_lines(B / f"{fname}.en", en_s)
        write_lines(B / f"{fname}.fr", fr_s)
        np.save(B / f"index/{fname}.npy", np.asarray(idx, dtype=np.int64))
        for rel in (f"{fname}.en", f"{fname}.fr", f"index/{fname}.npy"):
            written.append(rel)
            sha[rel] = sha256_file(B / rel)
        sets_meta[fname] = {
            "draft_name": draft,
            "parent": parent,
            "index_file": f"index/{fname}.npy",
            "rows": len(idx),
        }

    for f in ("heldout_un.en", "heldout_un.fr"):
        (B / f).write_bytes((S / f).read_bytes())
        written.append(f)
        sha[f] = sha256_file(B / f)
    if dry:
        (B / "NOT_FOR_TRAINING").write_text("dry run fixture\n", encoding="utf-8")
        written.append("NOT_FOR_TRAINING")
        sha["NOT_FOR_TRAINING"] = sha256_file(B / "NOT_FOR_TRAINING")

    inputs_meta = {
        f: {"sha256": sha256_file(S / f)}
        for f in ("ft_topk.en", "ft_topk.fr", "ft_topk.source",
                  "ft_random.en", "ft_random.fr", "ft_random.source",
                  "heldout_un.en", "heldout_un.fr")
    }
    if record_qe:
        inputs_meta["v2_scored.tsv"] = {"sha256": sha256_file(Q)}

    man_name = "dry_run_manifest.json" if dry else "manifest.json"
    written.append(man_name)
    man = {
        "written": written,
        "sha256": sha,
        "heldout_sets": {"heldout_un": {"n": 1}},
        "sets": sets_meta,
        "for_training": not dry,
        **({"dry_run": True} if dry else {}),
        "e06": {"inputs": inputs_meta, "src_pinned": False, "allow_unpinned_src": True},
        "e06_complete": True,
    }
    (B / man_name).write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")

    return {
        "S": S,
        "B": B,
        "Q": Q,
        "topk_en": topk_en,
        "topk_fr": topk_fr,
        "topk_lab": topk_lab,
        "qe_rows": qe_rows,
        "set_texts": set_texts,
        "band_sets": band_sets,
    }


def run_desc(ctx, *args) -> tuple[int, str]:
    return ctx.run([ctx.ROOT / "phase0/e06_describe.py", *args])


def suite(ctx) -> None:
    d = ctx.d

    # ---- 1. Dry-run fixture: N1 and N2 exact match against plain reference code ----
    fx = make_fixture(d / "dry_ok", dry=True, record_qe=True)
    snap_B = snapshot_tree(fx["B"])
    snap_S = snapshot_tree(fx["S"])
    out_dry = d / "dry_ok/out"

    rc1, o1 = run_desc(ctx, "--n1", "--from", fx["B"], "--out", out_dry)
    n1_path = out_dry / "describe_n1.json"
    ctx.check("N1 succeeds on a finished dry-run directory and writes describe_n1.json",
              rc1 == 0 and n1_path.is_file(), f"rc={rc1} {o1[-400:]}")
    n1 = json.loads(n1_path.read_text(encoding="utf-8")) if rc1 == 0 and n1_path.is_file() else {}
    ctx.check("N1 records dry_run metadata, for_training=False, and all nine sets",
              n1.get("for_training") is False and n1.get("from_kind") == "dry_run"
              and set(n1.get("sets", {})) == set(fx["set_texts"]), str(list(n1.get("sets", {}))))

    n1_diffs = []
    for fname, (en_s, fr_s) in fx["set_texts"].items():
        got_set = n1.get("sets", {}).get(fname, {})
        for side, lines in (("source", en_s), ("french", fr_s)):
            want = ref_n1_side(lines)
            ok_s, msg = n1_matches(got_set.get(side, {}), want)
            if not ok_s:
                n1_diffs.append(f"{fname}.{side}: {msg}")
    ctx.check("N1 matches plain no-hashing reference on every set, side, n in {1,2,3,4,8}, and unigram entropy",
              rc1 == 0 and not n1_diffs, "; ".join(n1_diffs[:4]))

    # Explicit edge-case assertions for N1 (confirming fixture actually exercised them):
    # (a) within-row-only repetition does not count as recurring:
    #     ft_un_random.source row 0 has "alpha beta alpha beta" (no overlap with rows 1, 5);
    #     ft_un_rep.source row 8 has an 8-gram repeated twice inside row 8 only (no overlap with rows 0, 1).
    rnd_src = n1.get("sets", {}).get("ft_un_random", {}).get("source", {}).get("ngrams", {})
    rnd_fr = n1.get("sets", {}).get("ft_un_random", {}).get("french", {}).get("ngrams", {})
    ctx.check("N1: an n-gram repeated inside one row only never counts as recurring in another row",
              rnd_src.get("1", {}).get("recurring_occurrences") == 0
              and rnd_src.get("2", {}).get("recurring_occurrences") == 0
              and rnd_src.get("3", {}).get("recurring_occurrences") == 0
              and rnd_fr.get("1", {}).get("recurring_occurrences") == 3    # 'été': 2x in row 0 + 1x in row 1
              and rnd_fr.get("2", {}).get("recurring_occurrences") == 0,
              str({"src": rnd_src, "fr": rnd_fr}))

    # (b) rows shorter than n (including sets with 0 occurrences at n=4/8 and 0-token sets):
    dn_src = n1.get("sets", {}).get("ft_un_div_narrow", {}).get("source", {}).get("ngrams", {})
    an_src = n1.get("sets", {}).get("ft_un_a_narrow", {}).get("source", {})
    r0_src = n1.get("sets", {}).get("ft_un_r0", {}).get("source", {})
    ctx.check("N1: rows shorter than n contribute none (null TTR/recurrence when 0 occurrences); 0-bit and null entropy",
              dn_src.get("8", {}).get("occurrences") == 0 and dn_src.get("8", {}).get("ttr") is None
              and dn_src.get("8", {}).get("recurrence_share") is None
              and an_src.get("unigram_entropy_bits") is None
              and an_src.get("ngrams", {}).get("1", {}).get("ttr") is None
              and r0_src.get("unigram_entropy_bits") == 0.0,
              str({"dn8": dn_src.get("8"), "an": an_src.get("unigram_entropy_bits"), "r0": r0_src.get("unigram_entropy_bits")}))

    # (c) 8-gram repeated inside one row only (row 8 of ft_un_rep): does NOT recur in N1,
    #     while the two 8-grams shared between rows 0 and 1 DO recur (4 of 14 occurrences, 11 types).
    rep_src8 = n1.get("sets", {}).get("ft_un_rep", {}).get("source", {}).get("ngrams", {}).get("8", {})
    ctx.check("N1: 8-gram repeated inside row 8 only is excluded from recurrence; shared 8-grams across rows 0 & 1 are included",
              rep_src8.get("occurrences") == 14 and rep_src8.get("types") == 11
              and rep_src8.get("recurring_occurrences") == 4
              and close_opt(rep_src8.get("recurrence_share"), 4 / 14),
              str(rep_src8))

    ctx.check("N1 prints source and French tables to stdout",
              "Source (.en)" in o1 and "French (.fr)" in o1 and "ft_un_div" in o1 and "ft_un_div_narrow_dd" in o1,
              o1[-400:])

    # ---- N2 on the same dry-run fixture ----
    rc2, o2 = run_desc(ctx, "--n2", "--src-dir", fx["S"], "--qe-tsv", fx["Q"], "--from", fx["B"], "--out", out_dry)
    n2_path = out_dry / "describe_n2.json"
    ctx.check("N2 succeeds on a finished dry-run directory and writes describe_n2.json",
              rc2 == 0 and n2_path.is_file(), f"rc={rc2} {o2[-400:]}")
    n2 = json.loads(n2_path.read_text(encoding="utf-8")) if rc2 == 0 and n2_path.is_file() else {}
    want_n2 = ref_n2(fx["topk_en"], fx["topk_fr"], fx["topk_lab"], fx["qe_rows"], fx["band_sets"])

    n2_diffs = []
    if n2.get("distinct_source_bigrams") != want_n2["distinct_source_bigrams"]:
        n2_diffs.append(f"distinct_source_bigrams: got {n2.get('distinct_source_bigrams')}, want {want_n2['distinct_source_bigrams']}")
    for label, g, w in [
        ("band", n2.get("band", {}), want_n2["band"]),
        ("by_source.un", n2.get("by_source", {}).get("un", {}), want_n2["by_source"]["un"]),
        ("by_source.non_un", n2.get("by_source", {}).get("non_un", {}), want_n2["by_source"]["non_un"]),
        ("by_rep.rep_gt_0", n2.get("by_rep", {}).get("rep_gt_0", {}), want_n2["by_rep"]["rep_gt_0"]),
        ("by_rep.rep_eq_0", n2.get("by_rep", {}).get("rep_eq_0", {}), want_n2["by_rep"]["rep_eq_0"]),
    ]:
        ok_g, msg = n2_group_matches(g, w)
        if not ok_g:
            n2_diffs.append(f"{label}: {msg}")
    if set(n2.get("sets", {})) != set(want_n2["sets"]):
        n2_diffs.append(f"sets keys: got {sorted(n2.get('sets', {}))}, want {sorted(want_n2['sets'])}")
    else:
        for sname, w in want_n2["sets"].items():
            ok_g, msg = n2_group_matches(n2["sets"][sname], w)
            if not ok_g:
                n2_diffs.append(f"sets.{sname}: {msg}")
    ctx.check("N2 matches plain no-hashing reference on band, UN/non-UN, rep>0/rep=0, and all six band sets",
              rc2 == 0 and not n2_diffs, "; ".join(n2_diffs[:4]))

    # Explicit edge-case assertions for N2:
    ctx.check("N2: ties in QE score break by file order, <2-token rows are counted apart and never flagged, and max duplicate QE wins",
              n2.get("band", {}).get("rows") == 14
              and n2.get("band", {}).get("flagged_rows") == 5
              and n2.get("band", {}).get("no_bigram_rows") == 2
              and n2.get("by_source", {}).get("un", {}).get("rows") == 9          # uppercase 'UN' is non-UN
              and n2.get("by_source", {}).get("non_un", {}).get("flagged_rows") == 2
              and n2.get("by_rep", {}).get("rep_gt_0", {}).get("rows") == 3       # rows 0, 1, 8 (within-row 8-gram)
              and n2.get("sets", {}).get("ft_un_div_narrow_dd", {}).get("flagged_rows") == 0
              and n2.get("sets", {}).get("ft_un_div_narrow_dd", {}).get("no_bigram_rows") == 1
              and n2.get("sets", {}).get("ft_un_div_narrow_dd", {}).get("flagged_share_of_rows_with_bigram") is None
              and n2.get("qe", {}).get("conflicting_duplicate_scores") == 2
              and close_opt(n2.get("qe", {}).get("max"), 0.950)
              and set(n2.get("non_band_sets_excluded", [])) == {"ft_un_random", "ft_un_r0", "ft_un_a_narrow"},
              str({k: n2.get(k) for k in ("band", "by_source", "by_rep", "qe", "non_band_sets_excluded")}))

    ctx.check("N2 prints summary table to stdout",
              "band (ft_topk)" in o2 and "rep > 0" in o2 and "ft_un_div_narrow" in o2, o2[-400:])

    ctx.check("neither --n1 nor --n2 modifies --from B or --src-dir S",
              snapshot_tree(fx["B"]) == snap_B and snapshot_tree(fx["S"]) == snap_S)

    # ---- 2. Production build fixture (manifest.json without recorded v2_scored.tsv) ----
    fxp = make_fixture(d / "prod_ok", dry=False, record_qe=False)
    out_prod = d / "prod_ok/out"
    rc_p1, o_p1 = run_desc(ctx, "--n1", "--from", fxp["B"], "--out", out_prod)
    rc_p2, o_p2 = run_desc(ctx, "--n2", "--src-dir", fxp["S"], "--qe-tsv", fxp["Q"], "--from", fxp["B"], "--out", out_prod)
    p1 = json.loads((out_prod / "describe_n1.json").read_text(encoding="utf-8")) if rc_p1 == 0 else {}
    p2 = json.loads((out_prod / "describe_n2.json").read_text(encoding="utf-8")) if rc_p2 == 0 else {}
    ctx.check("N1 and N2 work on a finished production build (manifest.json, even without recorded v2_scored.tsv)",
              rc_p1 == 0 and rc_p2 == 0
              and p1.get("from_kind") == "production" and p2.get("from_kind") == "production"
              and p2.get("inputs", {}).get("v2_scored.tsv", {}).get("matched_from_record") is None
              and p2.get("band") == n2.get("band"),
              f"rc1={rc_p1} rc2={rc_p2} {o_p1[-200:]} {o_p2[-200:]}")

    # ---- 3. Fail-closed checks: exit 1 and nothing written on missing / mismatching inputs ----
    # (a) --out is --from, inside --from, or --src-dir
    for label, extra in [
        ("--out == --from", ("--n1", "--from", fx["B"], "--out", fx["B"])),
        ("--out inside --from", ("--n1", "--from", fx["B"], "--out", fx["B"] / "sub")),
        ("--out == --src-dir", ("--n2", "--src-dir", fx["S"], "--qe-tsv", fx["Q"], "--from", fx["B"], "--out", fx["S"])),
    ]:
        rc, o = run_desc(ctx, *extra)
        ctx.check(f"refuses {label} (exit 1, B and S untouched)",
                  rc == 1 and "STOP" in o and snapshot_tree(fx["B"]) == snap_B and snapshot_tree(fx["S"]) == snap_S,
                  f"rc={rc} {o[-200:]}")

    # (b) tampered set file in B -> N1 and N2 both exit 1
    b_tamper = d / "tamper_set"
    shutil.copytree(fx["B"], b_tamper)
    with open(b_tamper / "ft_un_div.en", "a", encoding="utf-8") as f:
        f.write("extra tampered line\n")
    out_t = d / "tamper_set_out"
    rc, o = run_desc(ctx, "--n1", "--from", b_tamper, "--out", out_t)
    ctx.check("N1 refuses a build whose set file changed after build (sha256 mismatch -> exit 1)",
              rc == 1 and "ft_un_div.en" in o and not (out_t / "describe_n1.json").exists(), f"rc={rc} {o[-200:]}")

    # (c) missing set file in B -> exit 1
    b_miss = d / "miss_set"
    shutil.copytree(fx["B"], b_miss)
    (b_miss / "ft_un_rep.fr").unlink()
    rc, o = run_desc(ctx, "--n1", "--from", b_miss, "--out", d / "miss_set_out")
    ctx.check("N1 refuses a build with a missing set file (exit 1)",
              rc == 1 and "ft_un_rep.fr" in o, f"rc={rc} {o[-200:]}")

    # (d) tampered .npy index file in B -> N2 refuses (exit 1)
    b_npy = d / "tamper_npy"
    shutil.copytree(fx["B"], b_npy)
    np.save(b_npy / "index/ft_un_div.npy", np.asarray([0, 1], dtype=np.int64))
    rc, o = run_desc(ctx, "--n2", "--src-dir", fx["S"], "--qe-tsv", fx["Q"], "--from", b_npy, "--out", d / "tamper_npy_out")
    ctx.check("N2 refuses a build whose index .npy changed after build (exit 1)",
              rc == 1 and "index/ft_un_div.npy" in o, f"rc={rc} {o[-200:]}")

    # (e) empty directory, feasibility directory, E0.5 directory -> exit 1
    empty_b = d / "empty_b"
    empty_b.mkdir()
    rc, o = run_desc(ctx, "--n1", "--from", empty_b, "--out", d / "empty_out")
    ctx.check("refuses an empty directory with no manifest (exit 1)", rc == 1 and "STOP" in o, f"rc={rc} {o[-200:]}")

    feas_b = d / "feas_b"
    feas_b.mkdir()
    (feas_b / "feasibility_report.json").write_text('{"for_training": false, "files": {}}\n', encoding="utf-8")
    rc, o = run_desc(ctx, "--n1", "--from", feas_b, "--out", d / "feas_out")
    ctx.check("refuses a feasibility directory (no .en/.fr set files -> exit 1)",
              rc == 1 and "feasibility" in o, f"rc={rc} {o[-200:]}")

    e05_b = d / "e05_b"
    e05_b.mkdir()
    (e05_b / "manifest.json").write_text('{"e05_complete": true, "written": ["manifest.json"], "sha256": {}}\n',
                                         encoding="utf-8")
    rc, o = run_desc(ctx, "--n1", "--from", e05_b, "--out", d / "e05_out")
    ctx.check("refuses another experiment's manifest (e05_complete -> exit 1)",
              rc == 1 and "STOP" in o, f"rc={rc} {o[-200:]}")

    # (f) N2 source mismatch / missing source file
    s_bad = d / "src_bad"
    shutil.copytree(fx["S"], s_bad)
    write_lines(s_bad / "ft_topk.source", ["un"] * len(fx["topk_lab"]))
    rc, o = run_desc(ctx, "--n2", "--src-dir", s_bad, "--qe-tsv", fx["Q"], "--from", fx["B"], "--out", d / "src_bad_out")
    ctx.check("N2 refuses ft_topk.source whose sha256 disagrees with --from (exit 1)",
              rc == 1 and "ft_topk.source" in o and not (d / "src_bad_out/describe_n2.json").exists(), f"rc={rc} {o[-200:]}")

    s_miss = d / "src_miss"
    shutil.copytree(fx["S"], s_miss)
    (s_miss / "ft_topk.fr").unlink()
    rc, o = run_desc(ctx, "--n2", "--src-dir", s_miss, "--qe-tsv", fx["Q"], "--from", fx["B"], "--out", d / "src_miss_out")
    ctx.check("N2 refuses missing ft_topk.fr (exit 1)", rc == 1 and "MISSING" in o, f"rc={rc} {o[-200:]}")

    # (g) N2 QE TSV missing, sha256 mismatch against dry run, missing row, and non-numeric score
    rc, o = run_desc(ctx, "--n2", "--src-dir", fx["S"], "--qe-tsv", d / "no_such.tsv", "--from", fx["B"],
                     "--out", d / "no_qe_out")
    ctx.check("N2 refuses a missing --qe-tsv (exit 1)", rc == 1 and "MISSING" in o, f"rc={rc} {o[-200:]}")

    q_other = d / "other_qe.tsv"
    q_other.write_text(fx["Q"].read_text(encoding="utf-8") + "0.500\textra\textra\n", encoding="utf-8")
    rc, o = run_desc(ctx, "--n2", "--src-dir", fx["S"], "--qe-tsv", q_other, "--from", fx["B"],
                     "--out", d / "q_other_out")
    ctx.check("N2 refuses a --qe-tsv whose sha256 differs from what the dry run recorded (exit 1)",
              rc == 1 and "v2_scored.tsv" in o, f"rc={rc} {o[-200:]}")

    q_short = d / "short_qe.tsv"
    q_short_lines = [ln for ln in fxp["Q"].read_text(encoding="utf-8").splitlines() if "fr13 saison" not in ln]
    write_lines(q_short, q_short_lines)
    rc, o = run_desc(ctx, "--n2", "--src-dir", fxp["S"], "--qe-tsv", q_short, "--from", fxp["B"],
                     "--out", d / "q_short_out")
    ctx.check("N2 refuses a --qe-tsv that leaves any ft_topk row unmatched (exit 1)",
              rc == 1 and "not matched" in o and not (d / "q_short_out/describe_n2.json").exists(), f"rc={rc} {o[-200:]}")

    q_nan = d / "nan_qe.tsv"
    q_nan_lines = [ln for ln in fxp["Q"].read_text(encoding="utf-8").splitlines() if "fr13 saison" not in ln]
    q_nan_lines.append(f"not_a_float\t{fxp['topk_en'][13]}\t{fxp['topk_fr'][13]}")
    write_lines(q_nan, q_nan_lines)
    rc, o = run_desc(ctx, "--n2", "--src-dir", fxp["S"], "--qe-tsv", q_nan, "--from", fxp["B"],
                     "--out", d / "q_nan_out")
    ctx.check("N2 refuses a non-numeric QE score on a matched row (exit 1)",
              rc == 1 and "non-numeric" in o, f"rc={rc} {o[-200:]}")

    q_inf = d / "inf_qe.tsv"
    q_inf_lines = [ln for ln in fxp["Q"].read_text(encoding="utf-8").splitlines() if "fr13 saison" not in ln]
    q_inf_lines.append(f"nan\t{fxp['topk_en'][13]}\t{fxp['topk_fr'][13]}")
    write_lines(q_inf, q_inf_lines)
    rc, o = run_desc(ctx, "--n2", "--src-dir", fxp["S"], "--qe-tsv", q_inf, "--from", fxp["B"],
                     "--out", d / "q_inf_out")
    ctx.check("N2 refuses a non-finite QE score (nan/inf) on a matched row (exit 1)",
              rc == 1 and "non-finite" in o, f"rc={rc} {o[-200:]}")

    # (h) CLI usage errors (exit 64)
    rc_u1, _ = run_desc(ctx, "--from", fx["B"], "--out", d / "u1")
    rc_u2, _ = run_desc(ctx, "--n1", "--n2", "--from", fx["B"], "--out", d / "u2")
    rc_u3, _ = run_desc(ctx, "--n2", "--from", fx["B"], "--out", d / "u3")
    ctx.check("CLI usage errors (no mode, both modes, missing --src-dir/--qe-tsv) exit 64",
              rc_u1 == 64 and rc_u2 == 64 and rc_u3 == 64, f"rcs={(rc_u1, rc_u2, rc_u3)}")
