import json, hashlib
def sha(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()
man=json.load(open("dryrun_20261205/dry_run_manifest.json")); e=man["e06"]
n1=json.load(open("describe_20261205/describe_n1.json")); n2=json.load(open("describe_20261205/describe_n2.json")); ms=json.load(open("measure_20261205/measure_report.json"))
DN={k:v["draft_name"] for k,v in man["sets"].items()}
SKIP={"length_histogram","lengths","points","definition"}
def flat(o,p=""):
    if isinstance(o,dict):
        for k,v in o.items():
            if k in SKIP: continue
            yield from flat(v,f"{p}.{k}" if p else k)
    elif isinstance(o,list):
        if len(o)<=6 and all(not isinstance(x,(dict,list)) for x in o): yield p,o
        else:
            for i,v in enumerate(o[:40]): yield from flat(v,f"{p}[{i}]")
    else: yield p,o
print("# E0.6 dry run of 2026-12-05: every value for the registered text\n")
print("All values below were written by a script from the dry run manifest and the three measurement reports. Exact as recorded; shares are fractions unless a percent sign is shown.\n")
print("## Files and sha256")
for p in ("dryrun_20261205/dry_run_manifest.json","measure_20261205/measure_report.json","describe_20261205/describe_n1.json","describe_20261205/describe_n2.json"): print(f"- `{p}`: {sha(p)}")
print(f"- decisions file sha256 recorded in the manifest: {e.get('decisions_sha256')}")
print(f"- interpreter of the dry run: {json.dumps(e.get('built_with'))}; unidata: {json.dumps(e.get('unidata'))}")
print("\n## Checks of the dry run (all must be ok)")
for c in e["checks"]: print(f"- {'ok' if c.get('ok') else 'FAILED'}: {c['check']}" + (f" (value {c['value']})" if 'value' in c else ""))
print("\n## Pools, median rep, QE, lexicon")
for k in ("median_rep","pools","qe","lexicon_entries","lexicon_vs_lex_pkl"):
    for p,v in flat(e.get(k),k): print(f"- {p}: {v}")
print("\n## Per set: everything the manifest records (set name on disk = draft name)")
for s,v in e["sets"].items():
    print(f"\n### {s} = {DN[s]}")
    for p,x in flat(v): print(f"- {p}: {x}")
print("\n## Rule c2 grids")
for s,g in e["grids"].items():
    print(f"- {s} = {DN[s]}: targets {g['targets']}, tolerance {g['tolerance']}, forced rows {g['forced']['rows']}, grid points {len(g['points'])}, feasible points {sum(1 for x in g['points'] if x.get('feasible'))}")
print("\n## Overlaps (rows shared by two sets)")
for k,v in e["overlaps"].items(): print(f"- {k}: {v}")
print("\n## Subword pieces (measure report; model vocabulary {} ids, {} countable)".format(ms["spm"]["vocab_size"], ms["spm"]["countable_ids"]))
print("trainer tokenisation check:", json.dumps(ms["trainer_tokenisation"]), "\n")
print("| set | rows kept by trainer | rows over 256 | CR rows | source piece types | source vocab share | target piece types | target vocab share | source piece tokens kept | target piece tokens kept | source profile (types seen 1 / 2-5 / 6-20 / 21-100 / >100 times) | target profile | newstest2014 coverage k1 / k5 / k20 |")
print("|"+" --- |"*13)
pr=lambda d:" / ".join(str(d["profile"][k]) for k in ("1","2-5","6-20","21-100",">100"))
for s,v in ms["sets"].items():
    a,b=v["source"],v["target"]; nt=v.get("newstest2014_coverage") or {}
    print(f"| `{DN[s]}` | {v['rows_kept_by_trainer']:,} | {v['rows_over_max_seq_len']} | {v['rows_with_carriage_return']} | {a['piece_types']:,} | {a['vocab_share']*100:.2f}% | {b['piece_types']:,} | {b['vocab_share']*100:.2f}% | {v['source_piece_tokens_kept']:,} | {v['target_piece_tokens_kept']:,} | {pr(a)} | {pr(b)} | {nt.get('k1',float('nan')):.2f} / {nt.get('k5',float('nan')):.2f} / {nt.get('k20',float('nan')):.2f} |")
print("\nnewstest2014 itself:", json.dumps(ms["newstest2014"]), "; definition:", json.dumps(ms["definitions"].get("newstest2014_coverage")))
print("\n### Piece-level applied-token imbalance of each contrast pair")
print("| contrast | a | b | source imbalance | more source tokens | target imbalance | more target tokens | source piece types a / b | target piece types a / b |"); print("|"+" --- |"*9)
for c in ms["contrasts"]:
    print(f"| {c['contrast']} | `{DN[c['a']]}` | `{DN[c['b']]}` | {c['source_imbalance']*100:.2f}% | `{DN[c['more_source_tokens']]}` | {c['target_imbalance']*100:.2f}% | `{DN[c['more_target_tokens']]}` | {c['source_piece_types'][0]:,} / {c['source_piece_types'][1]:,} | {c['target_piece_types'][0]:,} / {c['target_piece_types'][1]:,} |")
ORDER=["ft_un_div","ft_un_rep","ft_un_random","ft_un_r0","ft_un_a_narrow","ft_un_div_narrow","ft_un_rep_dedup","ft_un_div_dd","ft_un_div_narrow_dd"]
for side,title in (("source","Source side (N1)"),("french","French side (N1)")):
    print(f"\n## N1 table, {title}: paste as is\n")
    print("| set | TTR n=1 | TTR n=2 | TTR n=3 | TTR n=4 | TTR n=8 | rec n=1 | rec n=2 | rec n=3 | rec n=4 | rec n=8 | unigram entropy (bits) |"); print("|"+" --- |"*12)
    for s in ORDER:
        d=n1["sets"][s][side]; g=d["ngrams"]
        print(f"| `{DN[s]}` | "+" | ".join(f"{g[n]['ttr']:.4f}" for n in "12348")+" | "+" | ".join(f"{g[n]['recurrence_share']:.4f}" for n in "12348")+f" | {d['unigram_entropy_bits']:.3f} |")
print("\n## N2 table: paste as is\n")
print("| slice | rows | flagged rows | flagged share | rows with under 2 tokens |"); print("|"+" --- |"*5)
def r(name,d): print(f"| {name} | {d['rows']:,} | {d['flagged_rows']:,} | {d['flagged_share']*100:.2f}% | {d['no_bigram_rows']} |")
r("whole `ft_topk` band",n2["band"]); r("UN rows of `ft_topk`",n2["by_source"]["un"]); r("non-UN rows of `ft_topk`",n2["by_source"]["non_un"]); r("`ft_topk` rows with `rep > 0`",n2["by_rep"]["rep_gt_0"]); r("`ft_topk` rows with `rep = 0`",n2["by_rep"]["rep_eq_0"])
for s in ("ft_un_div","ft_un_rep","ft_un_div_narrow","ft_un_rep_dedup","ft_un_div_dd","ft_un_div_narrow_dd"): r(f"`{DN[s]}`",n2["sets"][s])
print(f"\ndistinct source bigrams over the band: {n2['distinct_source_bigrams']:,}; QE summary: {json.dumps(n2['qe'])[:400]}")
