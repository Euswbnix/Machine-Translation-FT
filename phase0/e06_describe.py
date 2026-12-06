#!/usr/bin/env python3
"""E0.6 descriptive additions N1 and N2 (CPU-only, read-only on builds, reported only).

  N1 (per-set covariates):
    e06_describe.py --n1 --from B --out M
      Reads every set of the finished production build or dry-run directory B
      (every recorded file checked against its manifest sha256) and computes,
      separately for the source (.en) and French (.fr) sides:
        - n-gram type/token ratio for n in {1, 2, 3, 4, 8}
        - n-gram recurrence share (fraction of n-gram occurrences whose n-gram
          also occurs in at least one other row of the same set) for n in {1, 2, 3, 4, 8}
        - unigram Shannon entropy in bits
      Writes M/describe_n1.json and prints a summary table.

  N2 (bigram-coverage filter share over ft_topk):
    e06_describe.py --n2 --src-dir S --qe-tsv Q --from B --out M
      Checks B against its recorded sha256 and checks S/ft_topk.{en,fr,source}
      (and Q, when B recorded v2_scored.tsv) against B's recorded input sha256.
      Ranks ft_topk by QE score descending (ties in ascending file order), walks
      down maintaining the set H of seen source word bigrams, flags rows with
      >= 1 bigram and no new bigram, counts rows with < 2 tokens apart, and
      reports the flagged share over the band, UN vs non-UN, rep > 0 vs rep = 0,
      and every E0.6 set in B whose parent is ft_topk.
      Writes M/describe_n2.json and prints a summary table.

Never writes into B or S; nothing measured here feeds back into any set.
Exit codes: 0 measured; 1 STOP (missing or mismatching input); 64 usage error.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from e06_build import (  # noqa: E402
    Args,
    DRY_MANIFEST,
    EX_STOP,
    FEAS_REPORT,
    MANIFEST,
    NOT_FOR_TRAINING,
    SOURCE,
    Stop,
    Writer,
    gram_key,
    interpreter,
    is_e06_manifest,
    load_measured,
    read_lines,
    sha256_file,
    tokenize,
    toks,
)

N1_NS = (1, 2, 3, 4, 8)
N1_REPORT = "describe_n1.json"
N2_REPORT = "describe_n2.json"

# Sanity check that our inlined 64-bit blake2b calls match e06_build.gram_key.
assert hashlib.blake2b(b"e06 check", digest_size=8).digest() == gram_key("e06 check")


def guard_out(out_dir: Path, from_dir: Path, src_dir: Path | None = None) -> None:
    """Refuse to write into --from, --src-dir, a non-directory, or a build/feasibility dir."""
    rM = out_dir.resolve()
    rB = from_dir.resolve()
    if rM == rB or rB in rM.parents:
        raise Stop("--out is --from or inside it: e06_describe never writes into the build it reads")
    if src_dir is not None:
        rS = src_dir.resolve()
        if rM == rS or rS in rM.parents:
            raise Stop("--out is --src-dir or inside it: nothing is ever written into an input directory")
    if out_dir.exists() and not out_dir.is_dir():
        raise Stop(f"{out_dir} exists and is not a directory")
    for f in (MANIFEST, DRY_MANIFEST, FEAS_REPORT, NOT_FOR_TRAINING):
        if (out_dir / f).exists():
            raise Stop(f"{out_dir} holds {f}: descriptive outputs are written only into a directory of their own")


def load_build(B: Path) -> dict:
    """Validate and load a finished E0.6 production build or dry-run directory.

    Delegates full sha256 verification and .npy index loading to e06_build.load_measured
    after verifying that B is a finished production build or dry run (not a feasibility
    directory) and that its manifest lists .en, .fr, and index files consistently.
    """
    if not B.is_dir():
        raise Stop(f"{B} is not an existing directory")
    has_man = (B / MANIFEST).is_file()
    has_dry = (B / DRY_MANIFEST).is_file()
    has_feas = (B / FEAS_REPORT).is_file()
    if has_man and has_dry:
        raise Stop(f"{B} holds both {MANIFEST} and {DRY_MANIFEST}: ambiguous build directory")
    if has_feas and not (has_man or has_dry):
        raise Stop(f"{B} holds {FEAS_REPORT}: a feasibility directory has no .en/.fr set files; "
                   f"pass a finished build or dry-run directory")
    if has_feas:
        raise Stop(f"{B} mixes {FEAS_REPORT} with a manifest: ambiguous directory")
    if not (has_man or has_dry):
        raise Stop(f"{B} holds neither {MANIFEST} nor {DRY_MANIFEST}: not a finished build or dry run")

    rec_file = DRY_MANIFEST if has_dry else MANIFEST
    try:
        raw = json.loads((B / rec_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Stop(f"cannot read {B / rec_file}: {e}")
    if not (isinstance(raw, dict) and is_e06_manifest(raw, dry=has_dry)):
        raise Stop(f"{B / rec_file} is not a finished E0.6 {'dry-run' if has_dry else 'production'} manifest")

    written = raw["written"]
    want = raw.get("sha256")
    if (not written or written[-1] != rec_file or len(set(written)) != len(written)
            or not isinstance(want, dict) or set(want) != set(written) - {rec_file}
            or not all(isinstance(v, str) for v in want.values())):
        raise Stop(f"{B / rec_file}: manifest's written list and sha256 table disagree")

    raw_sets = raw.get("sets")
    if not isinstance(raw_sets, dict) or not raw_sets:
        raise Stop(f"{B / rec_file}: manifest lists no sets")
    for name, info in raw_sets.items():
        if (not isinstance(name, str) or not isinstance(info, dict)
                or not isinstance(info.get("parent"), str)
                or not isinstance(info.get("draft_name"), str)
                or not isinstance(info.get("index_file"), str)):
            raise Stop(f"{B / rec_file}: malformed set entry for {name!r}")
        if "rows" in info and (isinstance(info["rows"], bool) or not isinstance(info["rows"], int) or info["rows"] < 0):
            raise Stop(f"{B / rec_file}: invalid row count for {name!r}")
        for req_file in (f"{name}.en", f"{name}.fr", info["index_file"]):
            if req_file not in want:
                raise Stop(f"{B / rec_file}: {req_file} is not listed in the manifest's sha256 table")

    e06_meta = raw["e06"]
    if not isinstance(e06_meta.get("inputs"), dict):
        raise Stop(f"{B / rec_file}: manifest's e06.inputs is missing or invalid")

    rec = load_measured(B)
    for name, s in rec["sets"].items():
        info = raw_sets[name]
        s["en_file"] = f"{name}.en"
        s["fr_file"] = f"{name}.fr"
        s["en_sha256"] = want[f"{name}.en"]
        s["fr_sha256"] = want[f"{name}.fr"]
        s["index_sha256"] = want[info["index_file"]]
        if "rows" in info and len(s["idx"]) != info["rows"]:
            raise Stop(f"{B / info['index_file']}: has {len(s['idx']):,} indices, manifest records {info['rows']:,} rows")
    return rec


# ======================================================================================
# Addition N1: n-gram TTR, n-gram recurrence share, and unigram entropy
# ======================================================================================
def n1_side(lines: list[str]) -> dict:
    """Compute Addition N1 covariates for one side (source or French) of a set.

    Tokens are lowercased \\w+ (matching e06_build.tokenize / toks).
    - n = 1 uses exact token strings (small vocabulary, zero collision risk) for
      unigram TTR, unigram recurrence share, and Shannon unigram entropy in bits.
    - n in {2, 3, 4, 8} hashes each n-gram ' '.join(t[j:j+n]) to a 64-bit key using
      hashlib.blake2b(..., digest_size=8).digest() (identical to e06_build.gram_key;
      unambiguous because \\w+ tokens never contain spaces).
      Collision risk: for V distinct 64-bit keys (space 2^64 ~= 1.84e19), the
      birthday-bound probability of at least one collision is ~ V*(V - 1) / 2^65.
      For an E0.6 set (~214k rows, <= 6.5e6 distinct n-grams per side),
      P(any collision) <= 1.1e-6; even if one collision occurred, it would perturb
      a type count by 1 out of millions.
    """
    blake2b = hashlib.blake2b
    row_toks = tokenize(lines)

    # n = 1 (exact strings) + Shannon unigram entropy in bits
    occ1: collections.Counter[str] = collections.Counter()
    doc1: collections.Counter[str] = collections.Counter()
    for t in row_toks:
        if t:
            occ1.update(t)
            doc1.update(set(t))
    n_occ1 = sum(occ1.values())
    n_types1 = len(occ1)
    if n_occ1 > 0:
        n_rec1 = sum(c for w, c in occ1.items() if doc1[w] >= 2)
        ttr1: float | None = n_types1 / n_occ1
        rec1: float | None = n_rec1 / n_occ1
        counts = np.fromiter(occ1.values(), dtype=np.float64, count=n_types1)
        probs = counts / float(n_occ1)
        entropy_bits: float | None = float(-np.sum(probs * np.log2(probs)))
        if entropy_bits == 0.0:
            entropy_bits = 0.0  # avoid -0.0 when a single token type has probability 1
    else:
        n_rec1 = 0
        ttr1 = None
        rec1 = None
        entropy_bits = None

    ngrams: dict[str, dict] = {
        "1": {
            "occurrences": int(n_occ1),
            "types": int(n_types1),
            "ttr": ttr1,
            "recurring_occurrences": int(n_rec1),
            "recurrence_share": rec1,
        }
    }
    del occ1, doc1

    # n in (2, 3, 4, 8): 64-bit blake2b keys (inlines e06_build.gram_key)
    for n in N1_NS[1:]:
        all_buf = bytearray()
        doc_buf = bytearray()
        for t in row_toks:
            m = len(t) - n + 1
            if m <= 0:
                continue
            if m == 1:
                k = blake2b(" ".join(t).encode("utf-8"), digest_size=8).digest()
                all_buf.extend(k)
                doc_buf.extend(k)
            else:
                rk = [blake2b(" ".join(t[j:j + n]).encode("utf-8"), digest_size=8).digest()
                      for j in range(m)]
                all_buf.extend(b"".join(rk))
                doc_buf.extend(b"".join(set(rk)))
        n_occ = len(all_buf) // 8
        if n_occ == 0:
            ngrams[str(n)] = {
                "occurrences": 0,
                "types": 0,
                "ttr": None,
                "recurring_occurrences": 0,
                "recurrence_share": None,
            }
            continue
        all_a = np.frombuffer(all_buf, dtype="<u8")
        u_all, occ = np.unique(all_a, return_counts=True)
        del all_a, all_buf
        doc_a = np.frombuffer(doc_buf, dtype="<u8")
        u_doc, df = np.unique(doc_a, return_counts=True)
        del doc_a, doc_buf
        if not np.array_equal(u_all, u_doc):
            raise RuntimeError(f"internal error: unique key mismatch for n={n}")
        n_types = int(u_all.size)
        n_rec = int(occ[df >= 2].sum())
        ngrams[str(n)] = {
            "occurrences": int(n_occ),
            "types": n_types,
            "ttr": n_types / n_occ,
            "recurring_occurrences": n_rec,
            "recurrence_share": n_rec / n_occ,
        }

    return {
        "rows": len(lines),
        "tokens": int(n_occ1),
        "types": int(n_types1),
        "unigram_entropy_bits": entropy_bits,
        "ngrams": ngrams,
    }


def _fmt_num(v: float | None, width: int = 6, prec: int = 4) -> str:
    if v is None:
        return "n/a".rjust(width)
    return f"{v:{width}.{prec}f}"


def print_n1_table(sets_out: dict[str, dict]) -> None:
    hdr = (
        f"{'set':<22} {'rows':>8} | {'H(1)':>7} | "
        + " ".join(f"{'TTR' + str(n):>6}" for n in N1_NS)
        + " | "
        + " ".join(f"{'Rec' + str(n):>6}" for n in N1_NS)
    )
    sep = "-" * len(hdr)
    for side, label in (("source", "Source (.en)"), ("french", "French (.fr)")):
        print(f"\n== Addition N1: {label} ==")
        print(hdr)
        print(sep)
        for name, d in sets_out.items():
            sd = d[side]
            ng = sd["ngrams"]
            ttrs = " ".join(_fmt_num(ng[str(n)]["ttr"], 6, 4) for n in N1_NS)
            recs = " ".join(_fmt_num(ng[str(n)]["recurrence_share"], 6, 4) for n in N1_NS)
            print(f"{name:<22} {d['rows']:>8,} | {_fmt_num(sd['unigram_entropy_bits'], 7, 3)} | {ttrs} | {recs}")


def n1_mode(a) -> int:
    Bd, M = a.from_dir, a.out
    guard_out(M, Bd)
    rec = load_build(Bd)

    sets_out: dict[str, dict] = {}
    for name, s in rec["sets"].items():
        en_path = Bd / s["en_file"]
        fr_path = Bd / s["fr_file"]
        en_lines = read_lines(en_path)
        n_rows = len(en_lines)
        if n_rows != len(s["idx"]):
            raise Stop(f"{name}: {s['en_file']} has {n_rows:,} lines, {s['file']} has {len(s['idx']):,} indices")
        src_cov = n1_side(en_lines)
        del en_lines

        fr_lines = read_lines(fr_path)
        if len(fr_lines) != n_rows:
            raise Stop(f"{name}: {s['en_file']} has {n_rows:,} lines, {s['fr_file']} has {len(fr_lines):,}")
        fr_cov = n1_side(fr_lines)
        del fr_lines

        sets_out[name] = {
            "draft_name": s["draft"],
            "parent": s["parent"],
            "rows": n_rows,
            "source": {"file": s["en_file"], "sha256": s["en_sha256"], **src_cov},
            "french": {"file": s["fr_file"], "sha256": s["fr_sha256"], **fr_cov},
        }

    report = {
        "for_training": False,
        "what": "Addition N1: descriptive n-gram and unigram-entropy covariates of every set; reported only, matching nothing",
        "from": str(Bd),
        "from_kind": rec["kind"],
        "from_record": rec["record"],
        "from_record_sha256": rec["record_sha256"],
        "built_with": interpreter(),
        "ns": list(N1_NS),
        "definitions": {
            "tokens": "lowercased \\w+ (re.compile(r'\\w+', re.UNICODE), matching e06_build.toks)",
            "ttr": "distinct n-grams / n-gram occurrences across the set (rows shorter than n contribute none); null if 0 occurrences",
            "recurrence_share": "fraction of n-gram occurrences whose n-gram also occurs in at least one other row of the same set (row document frequency >= 2); null if 0 occurrences",
            "unigram_entropy_bits": "Shannon entropy in bits (-sum p log2 p) over the set's unigram token frequencies; null if 0 tokens",
            "hashing": "n = 1 uses exact token strings; n in {2, 3, 4, 8} hashes ' '.join(tokens) with 64-bit blake2b (same hash as e06_build.gram_key)",
        },
        "sets": sets_out,
    }
    blob = (json.dumps(report, indent=1) + "\n").encode("utf-8")
    w = Writer(M)
    try:
        w.publish(N1_REPORT, lambda: blob)
    finally:
        w.cleanup()

    print_n1_table(sets_out)
    print(f"\nN1 (NOT FOR TRAINING): {len(sets_out)} sets -> {M / N1_REPORT}")
    return 0


# ======================================================================================
# Addition N2: bigram-coverage filter share over ft_topk
# ======================================================================================
def load_qe_for_topk(en_path: Path, fr_path: Path, qe_path: Path) -> tuple[np.ndarray, int, int]:
    """Join ft_topk rows to QE scores from qe_path on exact en + TAB + fr bytes,
    matching e06_build.Builder.load_qe (maximum over conflicting duplicate scores).
    STOPs if line counts differ, ft_topk is empty, a matched score is invalid, or
    any ft_topk row is unmatched.
    """
    keys: dict[bytes, int | list[int]] = {}
    n = 0
    with open(en_path, encoding="utf-8", newline="\n") as fe, \
         open(fr_path, encoding="utf-8", newline="\n") as ff:
        for i, (x, y) in enumerate(itertools.zip_longest(fe, ff)):
            if x is None or y is None:
                raise Stop("ft_topk: .en and .fr differ in line count")
            k = x.rstrip("\n").encode("utf-8") + b"\t" + y.rstrip("\n").encode("utf-8")
            prev = keys.get(k)
            if prev is None:
                keys[k] = i
            elif isinstance(prev, int):
                keys[k] = [prev, i]
            else:
                prev.append(i)
            n = i + 1
    if n == 0:
        raise Stop(f"{en_path} is empty")

    qe = np.full(n, np.nan, dtype=np.float64)
    conflicts = 0
    with open(qe_path, "rb", buffering=1 << 24) as f:
        for ln_no, ln in enumerate(f, 1):
            sc, sep, rest = ln.partition(b"\t")
            if not sep:
                continue
            v = keys.get(rest.rstrip(b"\n"))
            if v is None:
                continue
            try:
                s = float(sc)
            except ValueError:
                raise Stop(f"{qe_path}:{ln_no}: non-numeric QE score {sc!r} on a matched ft_topk pair")
            if not math.isfinite(s):
                raise Stop(f"{qe_path}:{ln_no}: non-finite QE score {s!r} on a matched ft_topk pair")
            idxs = (v,) if isinstance(v, int) else v
            for idx in idxs:
                cur = qe[idx]
                if not np.isnan(cur) and cur != s:
                    conflicts += 1
                qe[idx] = s if np.isnan(cur) else max(cur, s)
    del keys

    unmatched = int(np.isnan(qe).sum())
    if unmatched:
        raise Stop(f"{unmatched:,} of {n:,} ft_topk rows were not matched in {qe_path}")
    return qe, conflicts, n


def compute_has_rep(en_path: Path, n: int) -> np.ndarray:
    """Boolean mask of rows with rep > 0 over ft_topk.en, matching e06_build.rep_within.

    Each 8-gram ' '.join(t[j:j+8]) is hashed with 64-bit blake2b (identical to
    e06_build.gram_key). A row has rep > 0 iff it has >= 8 tokens and at least one
    of its 8-grams has total count > 1 across all rows of ft_topk (including an
    8-gram repeated within the same row, matching e06_build.rep_within). Rows with
    fewer than 8 tokens have rep == 0.

    Collision risk: over ft_topk (926,999 rows, <= 2.5e7 distinct 8-grams), the
    birthday-bound probability of at least one 64-bit collision is
    ~ V*(V - 1) / 2^65 <= 1.7e-5; this is the exact hash already used by
    e06_build.py, e05_build.py, and e04_split.py to define rep.
    """
    blake2b = hashlib.blake2b
    row_n8 = np.zeros(n, dtype=np.int32)
    buf8 = bytearray()
    with open(en_path, encoding="utf-8", newline="\n") as f:
        i = -1
        for i, ln in enumerate(f):
            if i >= n:
                raise Stop(f"{en_path}: line count grew during read (>{n:,})")
            t = toks(ln.rstrip("\n"))
            m = len(t) - 7
            if m > 0:
                row_n8[i] = m
                buf8.extend(b"".join(
                    blake2b(" ".join(t[j:j + 8]).encode("utf-8"), digest_size=8).digest()
                    for j in range(m)
                ))
        if i + 1 != n:
            raise Stop(f"{en_path}: line count changed during read ({i + 1:,} vs {n:,})")

    has_rep = np.zeros(n, dtype=bool)
    n_occ = len(buf8) // 8
    if n_occ < 2:
        return has_rep

    keys8 = np.frombuffer(buf8, dtype="<u8")
    s = np.sort(keys8)
    repeated = np.unique(s[:-1][s[:-1] == s[1:]])
    del s
    if repeated.size == 0:
        return has_rep

    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(row_n8, out=offsets[1:])
    last = repeated.size - 1
    chunk_rows = 50_000
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        k0, k1 = int(offsets[r0]), int(offsets[r1])
        if k0 == k1:
            continue
        ck = keys8[k0:k1]
        pos = np.searchsorted(repeated, ck)
        hit = (pos < repeated.size) & (repeated[np.minimum(pos, last)] == ck)
        cs = np.empty(hit.size + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(hit, out=cs[1:])
        loc = offsets[r0:r1 + 1] - k0
        has_rep[r0:r1] = (cs[loc[1:]] - cs[loc[:-1]]) > 0
    return has_rep


def bigram_coverage_walk(en_path: Path, qe: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Walk ft_topk.en ranked by QE score descending (ties in ascending file order).

    Maintains the set H of 64-bit blake2b bigram keys (identical to e06_build.gram_key:
    blake2b(' '.join((w0, w1)).encode('utf-8'), digest_size=8).digest()) seen so far.
    A row is flagged iff it has >= 1 bigram (>= 2 tokens) and none of its bigrams is
    new; rows with < 2 tokens are counted apart in no_bigram and are never flagged.

    Collision risk: over ft_topk (926,999 rows, <= 1e7 distinct source bigrams), the
    birthday-bound probability of at least one 64-bit collision in H is
    ~ V*(V - 1) / 2^65 <= 2.7e-6 (expected colliding pairs < 3e-6). A single collision
    would falsely treat one unseen bigram as already in H.
    """
    n = qe.size
    lines = read_lines(en_path)
    if len(lines) != n:
        raise Stop(f"{en_path}: line count changed during read ({len(lines):,} vs {n:,})")
    # Highest QE first; stable sort preserves ascending file order on equal scores.
    order = np.argsort(-qe, kind="stable")

    blake2b = hashlib.blake2b
    seen: set[bytes] = set()
    flagged = np.zeros(n, dtype=bool)
    no_bigram = np.zeros(n, dtype=bool)
    for idx_np in order:
        i = int(idx_np)
        t = toks(lines[i])
        m = len(t) - 1
        if m <= 0:
            no_bigram[i] = True
            continue
        has_new = False
        for j in range(m):
            k = blake2b(f"{t[j]} {t[j + 1]}".encode("utf-8"), digest_size=8).digest()
            if k not in seen:
                seen.add(k)
                has_new = True
        if not has_new:
            flagged[i] = True
    n_distinct_bigrams = len(seen)
    del seen, lines, order
    return flagged, no_bigram, n_distinct_bigrams


def n2_group(flagged: np.ndarray, no_bigram: np.ndarray, sel) -> dict:
    """Summarize N2 flagged and no-bigram counts/shares for a slice, mask, or index array."""
    f = flagged[sel]
    nb = no_bigram[sel]
    rows = int(f.size)
    n_flag = int(f.sum())
    n_nb = int(nb.sum())
    n_with = rows - n_nb
    return {
        "rows": rows,
        "flagged_rows": n_flag,
        "no_bigram_rows": n_nb,
        "rows_with_bigram": n_with,
        "flagged_share": n_flag / rows if rows else None,
        "flagged_share_of_rows_with_bigram": n_flag / n_with if n_with else None,
        "no_bigram_share": n_nb / rows if rows else None,
    }


def _fmt_pct(v: float | None) -> str:
    return "     n/a" if v is None else f"{100.0 * v:7.3f}%"


def print_n2_table(report: dict) -> None:
    hdr = f"{'group':<36} | {'rows':>9} | {'flagged':>9} | {'flag%':>8} | {'flag/bg%':>8} | {'no_bg':>7} | {'no_bg%':>8}"
    sep = "-" * len(hdr)
    print("\n== Addition N2: bigram-coverage filter share over ft_topk ==")
    print(hdr)
    print(sep)

    def row(label: str, g: dict) -> None:
        print(
            f"{label:<36} | {g['rows']:>9,} | {g['flagged_rows']:>9,} | "
            f"{_fmt_pct(g['flagged_share'])} | {_fmt_pct(g['flagged_share_of_rows_with_bigram'])} | "
            f"{g['no_bigram_rows']:>7,} | {_fmt_pct(g['no_bigram_share'])}"
        )

    row("band (ft_topk)", report["band"])
    row(f"source == {SOURCE!r}", report["by_source"]["un"])
    row(f"source != {SOURCE!r}", report["by_source"]["non_un"])
    row("rep > 0", report["by_rep"]["rep_gt_0"])
    row("rep = 0", report["by_rep"]["rep_eq_0"])
    print(sep)
    for name, g in report["sets"].items():
        draft = g["draft_name"]
        label = name if draft == name else f"{name} ({draft})"
        row(label, g)


def n2_mode(a) -> int:
    Bd, M, S, Q = a.from_dir, a.out, a.src_dir, a.qe_tsv
    guard_out(M, Bd, S)
    rec = load_build(Bd)
    if not S.is_dir():
        raise Stop(f"{S} is not an existing directory")

    inputs: dict[str, dict] = {}
    for f in ("ft_topk.en", "ft_topk.fr", "ft_topk.source"):
        p = S / f
        if not p.is_file():
            raise Stop(f"MISSING input: {p}")
        have = sha256_file(p)
        entry = rec["inputs"].get(f)
        want = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(want, str):
            raise Stop(f"{Bd} ({rec['record']}) does not record a sha256 for {f}")
        if have != want:
            raise Stop(f"{p} is not the file {Bd} was built from (sha256 {have[:16]}..., recorded {want[:16]}...)")
        inputs[f] = {"path": str(p), "sha256": have, "matched_from_record": True}

    if not Q.is_file():
        raise Stop(f"MISSING input: {Q}")
    qe_sha = sha256_file(Q)
    qe_entry = rec["inputs"].get("v2_scored.tsv")
    want_qe = qe_entry.get("sha256") if isinstance(qe_entry, dict) else None
    if isinstance(want_qe, str) and qe_sha != want_qe:
        raise Stop(f"{Q} is not the v2_scored.tsv {Bd} recorded (sha256 {qe_sha[:16]}..., recorded {want_qe[:16]}...)")
    inputs["v2_scored.tsv"] = {
        "path": str(Q),
        "sha256": qe_sha,
        "matched_from_record": True if isinstance(want_qe, str) else None,
    }

    en_path = S / "ft_topk.en"
    fr_path = S / "ft_topk.fr"
    src_path = S / "ft_topk.source"

    qe, conflicts, n = load_qe_for_topk(en_path, fr_path, Q)

    lab_lines = read_lines(src_path)
    if len(lab_lines) != n:
        raise Stop(f"ft_topk: .en/.fr have {n:,} lines, .source has {len(lab_lines):,}")
    is_un = np.fromiter((lb == SOURCE for lb in lab_lines), dtype=bool, count=n)
    del lab_lines

    band_sets: dict[str, dict] = {}
    excluded_sets: list[str] = []
    for name, s in rec["sets"].items():
        if s["parent"] != "ft_topk":
            excluded_sets.append(name)
            continue
        idx = np.asarray(s["idx"], dtype=np.int64)
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise Stop(f"{name}: index out of range for ft_topk ({n:,} rows)")
        if len(set(s["idx"])) != len(s["idx"]):
            raise Stop(f"{name}: duplicate row indices in {s['file']}")
        band_sets[name] = {"draft_name": s["draft"], "idx": idx}
    if not band_sets:
        raise Stop(f"{Bd} has no sets with parent 'ft_topk'")

    has_rep = compute_has_rep(en_path, n)
    flagged, no_bigram, n_distinct_bigrams = bigram_coverage_walk(en_path, qe)

    report = {
        "for_training": False,
        "what": "Addition N2: bigram-coverage filter share over ft_topk; descriptive only, decides nothing",
        "from": str(Bd),
        "from_kind": rec["kind"],
        "from_record": rec["record"],
        "from_record_sha256": rec["record_sha256"],
        "inputs": inputs,
        "built_with": interpreter(),
        "qe": {
            "rows_matched": int(n),
            "min": float(np.min(qe)),
            "max": float(np.max(qe)),
            "conflicting_duplicate_scores": int(conflicts),
        },
        "distinct_source_bigrams": int(n_distinct_bigrams),
        "definitions": {
            "ranking": "ft_topk rows sorted by QE score descending, ties broken by ascending file order",
            "tokens": "lowercased \\w+ (re.compile(r'\\w+', re.UNICODE), matching e06_build.toks)",
            "flagged": "row has >= 1 source word bigram (>= 2 tokens) and none of its bigrams is new relative to higher-ranked rows",
            "no_bigram_rows": "rows with < 2 source tokens (0 bigrams), counted apart and never flagged",
            "flagged_share": "flagged_rows / rows (flagged_share_of_rows_with_bigram = flagged_rows / rows_with_bigram is also reported)",
            "un_source": f"ft_topk.source line == {SOURCE!r}",
            "rep": "e06_build.rep_within over ft_topk.en (8-gram count > 1 across ft_topk; rows with < 8 tokens have rep = 0)",
            "hashing": "64-bit blake2b over ' '.join(tokens) (same hash as e06_build.gram_key)",
        },
        "band": n2_group(flagged, no_bigram, slice(None)),
        "by_source": {
            "un": n2_group(flagged, no_bigram, is_un),
            "non_un": n2_group(flagged, no_bigram, ~is_un),
        },
        "by_rep": {
            "rep_gt_0": n2_group(flagged, no_bigram, has_rep),
            "rep_eq_0": n2_group(flagged, no_bigram, ~has_rep),
        },
        "sets": {
            name: {"draft_name": s["draft_name"], "parent": "ft_topk", **n2_group(flagged, no_bigram, s["idx"])}
            for name, s in band_sets.items()
        },
        "non_band_sets_excluded": excluded_sets,
    }
    blob = (json.dumps(report, indent=1) + "\n").encode("utf-8")
    w = Writer(M)
    try:
        w.publish(N2_REPORT, lambda: blob)
    finally:
        w.cleanup()

    print_n2_table(report)
    print(f"\nN2 (NOT FOR TRAINING): {n:,} band rows, {n_distinct_bigrams:,} distinct source bigrams -> {M / N2_REPORT}")
    return 0


def main(argv=None) -> int:
    ap = Args(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n1", action="store_true",
                    help="Addition N1: per-set n-gram TTR, recurrence share, and unigram entropy")
    ap.add_argument("--n2", action="store_true",
                    help="Addition N2: bigram-coverage filter share over ft_topk")
    ap.add_argument("--from", dest="from_dir", type=Path,
                    help="finished E0.6 production build or dry-run directory (read only)")
    ap.add_argument("--out", type=Path,
                    help="output directory for describe_n1.json / describe_n2.json")
    ap.add_argument("--src-dir", type=Path,
                    help="--n2: source directory holding ft_topk.{en,fr,source}")
    ap.add_argument("--qe-tsv", type=Path,
                    help="--n2: scored TSV (score<TAB>en<TAB>fr) for QE ranking")
    a = ap.parse_args(argv)

    if bool(a.n1) == bool(a.n2):
        ap.error("choose exactly one mode: --n1 or --n2")
    if a.n1:
        if a.src_dir is not None or a.qe_tsv is not None:
            ap.error("--src-dir and --qe-tsv apply to --n2 only")
        need = {"--from": a.from_dir, "--out": a.out}
    else:
        need = {"--src-dir": a.src_dir, "--qe-tsv": a.qe_tsv, "--from": a.from_dir, "--out": a.out}
    lacking = [k for k, v in need.items() if v is None]
    if lacking:
        ap.error("missing " + ", ".join(lacking))

    try:
        return n1_mode(a) if a.n1 else n2_mode(a)
    except Stop as e:
        print(f"STOP: {e}\nNothing written.", file=sys.stderr)
        return EX_STOP


if __name__ == "__main__":
    raise SystemExit(main())
