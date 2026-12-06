#!/usr/bin/env python3
"""FLORES+ jsonl -> one sentence per line, for e06_decode.py (--flores-src / --flores-ref).

    python3 phase0/e06_flores_text.py --flores-dir DIR --sums phase0/next/flores_plus_SHA256SUMS \
        --out OUT_DIR [--split devtest] [--src eng_Latn] [--ref fra_Latn]

Reads DIR/<split>/<lang>.jsonl for the two languages, after checking each file's sha256 against
the pinned list. Writes OUT_DIR/<split>.en and OUT_DIR/<split>.fr (LF line ends, UTF-8) and
OUT_DIR/<split>.manifest.json with the input and output sha256 and the row count.

Stops (exit 1, nothing written) when: a file's sha256 is not the pinned one; a row is not a JSON
object with an integer "id" and a string "text"; ids are not 0..n-1 in file order; the two
languages do not have the same ids; a text is empty or holds a line break.

Downloads nothing and handles no credentials: the author obtains the files under the dataset's
access terms. The outputs are derived from a gated dataset and are not committed or redistributed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

LINE_BREAKS = ("\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", " ", " ")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(p: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").split("\n"):
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        if len(digest) != 64 or not name:
            raise SystemExit(f"STOP: unreadable line in {p}: {line!r}")
        out[name] = digest
    return out


def read_texts(p: Path) -> list[str]:
    texts: list[str] = []
    raw = p.read_bytes().decode("utf-8")
    rows = raw.split("\n")
    if rows and rows[-1] == "":
        rows.pop()
    for i, row in enumerate(rows):
        try:
            obj = json.loads(row)
        except json.JSONDecodeError as e:
            raise SystemExit(f"STOP: {p} row {i}: not JSON ({e})")
        if not isinstance(obj, dict) or type(obj.get("id")) is not int or not isinstance(obj.get("text"), str):
            raise SystemExit(f"STOP: {p} row {i}: needs an integer id and a string text")
        if obj["id"] != i:
            raise SystemExit(f"STOP: {p} row {i}: id {obj['id']} is not the row's position")
        t = obj["text"]
        if not t.strip() or any(c in t for c in LINE_BREAKS):
            raise SystemExit(f"STOP: {p} row {i}: empty text or a line break inside the text")
        texts.append(t)
    return texts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores-dir", required=True)
    ap.add_argument("--sums", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--src", default="eng_Latn")
    ap.add_argument("--ref", default="fra_Latn")
    a = ap.parse_args(argv)

    root = Path(a.flores_dir).expanduser()
    sums = read_sums(Path(a.sums).expanduser())
    record: dict = {"split": a.split, "inputs": {}, "outputs": {}}
    sides: dict[str, list[str]] = {}
    for ext, lang in (("en", a.src), ("fr", a.ref)):
        name = f"{a.split}/{lang}.jsonl"
        if name not in sums:
            raise SystemExit(f"STOP: {name} is not in the pinned list {a.sums}")
        got = sha256_file(root / name)
        if got != sums[name]:
            raise SystemExit(f"STOP: {name}: sha256 {got} is not the pinned {sums[name]}")
        record["inputs"][name] = got
        sides[ext] = read_texts(root / name)
    if len(sides["en"]) != len(sides["fr"]):
        raise SystemExit(f"STOP: row counts differ: {len(sides['en'])} and {len(sides['fr'])}")
    record["rows"] = len(sides["en"])

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for ext, texts in sides.items():
        data = ("\n".join(texts) + "\n").encode("utf-8")
        target = out / f"{a.split}.{ext}"
        target.write_bytes(data)
        record["outputs"][target.name] = hashlib.sha256(data).hexdigest()
    (out / f"{a.split}.manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
