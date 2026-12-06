# Draft pre-registrations: E0.6, E0.7, E1.0

**Status: DRAFTS, written 2026-10-16. Nothing here is registered.** Each section is written in the
form of PROTOCOL.md "E0.5" so that, once the author has decided its OPEN DECISIONS, it can go into
PROTOCOL.md with each open item replaced by its choice. It is then committed and tagged before the
first run, as E0.5 was (tag `e05-prereg-v1`). Every number below comes from one of the sources
listed next. A number worked out from them is marked *derived*, and anything that could not be
verified is marked **to check**.

**This file is the only place** where the outcome rules of E0.6, E0.7 and E1.0, the reading of
each outcome, and the numbered OPEN DECISIONS are stated. `WMT2027_PLAN.md` (schedule, cost,
dependencies) and `eamt2027_outline.md` (what the paper says in each slot) point here by section
and decision number, and `reading_list.md` names the decision number for each of its items. A
change to a rule, a reading or a decision is made here only.

Sources:
- `phase0/README.md`, "E0.5 RESULT (2026-10-16)" and "E0.4 RESULT"
- `PROTOCOL.md`, "E0.4" and "E0.5" (also D3, D4, D8 and D9 of the E0.3 decisions, which E0.5 inherits)
- `phase0/PRIOR_ART_E04.md`
- `phase0/next/groundwork.json`: "notes" (10 papers), "vocab", "ende" and "llm" memos
- `phase0/next/e06_feasibility.md` (`vocab/` and `ende/` below mean `phase0/next/vocab/` and
  `phase0/next/ende/`; bulk files in `~/mt_local/phase0_next/`, sha256 in `phase0/next/SHA256SUMS`)
- the previous `WMT2027_PLAN.md` (in git history), keeping only what survives E0.3, and the new
  plan draft that replaces it
- Code that was read to pin down definitions: `phase0/e05_build.py`, `phase0/e04_split.py`,
  `phase0/e03_build_controls.py`, `phase0/rebuild_corpus.py`, `phase0/probe_stats.py`,
  `phase0/e05_run.sh`, the vocab memo's scratch scripts (`vocab/common.py`, `a1.py`, `a5.py`,
  `a8.py`, `a8_lib.py`, `a12.py`), and the ende memo's `ende/s1_labels.py`, `s1_report.json` and
  `s2_bands.py`
- a scratch rebuild of `rep_dedup` and `div_dd` to the definitions below, from the pinned
  `ft_topk` files (Mac, Python 3.14.3, 2026-10-16), made only to check the feasibility file; its
  values are marked "scratch rebuild" and are replaced by `e06_build.py`'s dry run

## What is fixed before these drafts

- **Venue.** EAMT 2027, research-technical track, up to 10 pages. Its 2027 call is not out yet.
  For EAMT 2026 the deadline was 18 March 2026 (extended to 27 March), and the research-technical
  track accepted 31 of 55 submissions (56%); these 2026 figures come from a web lookup during
  planning and are not in the sources listed below (**to check** against the EAMT 2026 call or
  proceedings). If 2027 keeps 2026's calendar, results are needed by mid-March 2027 (**to check**
  when the call appears). WMT 2027 (summer 2027) is the extended follow-up.
- **E0.5 result.** Q1 YES: inside UN text the repetitive half is 2.63 BLEU worse than the diverse
  half (t = 33.3). Q2 outcome B: the diverse half is 0.58 BLEU worse than matched random UN text
  (t = −7.0). E0.4 replicates (3.04 BLEU, against E0.4's 2.73). Secondary: on heldout_un both UN
  halves lose 2.1-2.7 BLEU against the baseline while random UN text gains 0.20.
- **What "C1" means here.** In these drafts C1 is the Q1 result: inside the QE top band, the
  repetitive half costs more out-of-domain translation quality than the diverse half (E0.5's Q1:
  en-fr UN text, CometKiwi-22, one base model, measured by newstest2014 BLEU). Each experiment
  below names its own measure. This is not `PRIOR_ART_E04.md`'s labelling, where C1 is the
  selection claim (QE top-k preferentially selects repetitive, lexically thin text) and the damage
  claim is C2.
- **Novelty.** The bare phenomenon (a QE top slice doing no better than random) is already
  published: Waldendorf et al. 2025, Chimoto et al. 2024, Tan et al. 2024 and Finkelstein et al.
  2024. NRC (Lo et al. 2018; Bernier-Colborne & Lo 2019) remarked that top-ranked sentences are
  redundant. No text produced from these experiments may claim "first to observe". The
  contribution is the controlled account of *why*.
- **Objections that must be answered by experiments, not by prose:**
  1. Saunders & DeNeefe 2024: forgetting is predicted by the vocabulary coverage of the
     fine-tuning set, so "repetitive" may only stand in for low coverage. E0.6 tests this for the
     coverage measure chosen in its OPEN DECISION 1, provided `div_narrow` can be built within ±2%
     (feasibility run, 2026-10-19, descriptive: it can under OD 1(a), (b) and (d), under (b) only
     with OPEN DECISION 2 = c2; (c) is not built by the script).
  2. "Just deduplicate" (Koehn et al. 2018; Waldendorf et al. 2025). E0.6 tests the
     exact-duplicate form. Near-duplicate removal (Waldendorf et al.'s BiCleaner
     `--aggressive_dedup`) is not in E0.6: the plan places it in W4 (WMT 2027), beside the NRC
     arms.
  3. Peter et al. 2023: QE filtering beats random when keeping 50% and training to convergence.
     Every claim is therefore scoped to an extreme top band (about the top 6% of the reused en-fr
     pool) and to fine-tuning. E0.7 and E1.0 extend the scope; none of the three experiments
     licenses a claim about QE filtering in general.
  4. The NRC redundancy re-ranking is the obvious baseline for any *remedy*. None of the three
     experiments tests a remedy, so no text may claim one until an experiment with that baseline
     has been registered and run. The plan places the remedy and its NRC arms in W4 (WMT 2027).
- **Order:** E0.6, then E0.7, then E1.0. GPU work runs on rented cards, and the author rents when
  told. No script in these designs handles credentials. Anything gated (FLORES+, Gemma) is accepted
  on the author's own Hugging Face account, and the author places any token on the box.
- **When to decide.** The dates are `WMT2027_PLAN.md` §4 and §7, not restated here. In order:
  E0.6's decisions at the end of the reading week (26 October to 1 November 2026), so that its
  coverage measure (OPEN DECISION 1) is chosen after Saunders & DeNeefe have been read; then the
  tag `e06-prereg-v1`, and E0.6 runs on R1, rented once the tag is pushed (plan §4: tag target
  Tue 3 November; if the tag slips, at the start of the R2 window), not on 24-25 October. E0.7's
  decisions come next and E1.0's last, because E1.0's vocabulary-matched set depends on E0.6's
  result.

**What survives of the previous `WMT2027_PLAN.md`.** Its thesis that QE filtering is covert
domain selection is refuted, not by the E0.3 gate verdict itself but by the in-domain results of
the lr-1.0 follow-up to E0.3 and of E0.5 (`phase0/README.md`; plan §0.3 item 1), and the
domain-shift statistic, the dose-response fit and the R/N/Q/D/C grid go with it.
Five things survive:
- multi-seed noise floors, reported beside every contrast (its E4.1);
- evaluation with a metric outside the COMET family, MetricX-24, alongside chrF and BLEU (its
  E2.5 and E3.2);
- an LLM arm that includes full-fine-tuning runs, so that "LoRA hides it" is answered with data
  (its E3.1, rescoped in E1.0 below to about 53 GPU-hours against its 100);
- a second language pair (its E2.6, which becomes E0.7);
- pre-registration with a timestamped tag and no arXiv.

One correction carries over. The previous plan cites "Zhou & Savova (arXiv 2503.07329)". The arXiv
page lists Bui, Savova and Wang (IJCNLP-AACL 2025), and its abstract does not mention LoRA. Nothing
below relies on that paper, and the new plan (§6.2) already makes the correction.

**Common to all three (inherited from E0.5 and restated in each section):**
- A gap counts only if it exceeds the seed-noise floor (the larger seed sd of the two sets) *and*
  is Welch-significant at 0.05, two-sided, using the exact critical value at the fractional
  Welch-Satterthwaite df (`phase0/probe_stats.py`, `contrast()`).
- A contrast that does not clear the rule is reported as **not detected**, with the smallest gap
  the rule could have called beside it (`bound` = max(noise, crit × se)). It is never reported as
  "equal".
- Every build is fail-closed and works from pinned inputs. The manifest is written last, and the
  run of record is built on the machine where it trains, with the interpreter recorded (the `\w+`
  tokens follow the interpreter's Unicode tables).
- All runs of one experiment are done on one machine in one session.
- Seeds, sets, step counts and statistics are fixed before any run and may not be changed after
  results exist.

---

## E0.6 — does the repetitive half cost beyond vocabulary coverage and beyond exact duplicates, and does a vocabulary-capped random set carry part of the gap to random text? (decisions taken 2026-12-05; dry run 2026-12-05; one review 2026-12-06; registered by the tag `e06-prereg-v1`)

E0.5 showed, inside UN text and at matched size and length histogram, that the repetitive half of
the QE top band costs 2.63 BLEU more on newstest2014 than the diverse half, and that the diverse
half is still 0.58 BLEU worse than matched random UN text. `e05_build.py` matches only source, size
and length; exact-pair pretraining exposure (36.7 / 36.7%, PROTOCOL's dry run) and mean QE
(0.8990 / 0.8993, vocab memo) were measured nearly equal, not matched by design. Exposure is near-equal
as a share of rows; how often the base saw those pairs is not equal: the repetitive half's exposed pairs sit on more corpus lines (1.158 against 1.043), so per row the base presented its pairs 1.056 times against 0.951 (base-replay check, 18 October 2026); this belongs to the duplicate strand of the bundle. Three things it
left open are each a reviewer's first question:

1. **"Repetitive" is a bundle.** The two UN halves also differ in vocabulary (25,134 against 33,874
   source word types) and in duplicate source sentences (8.45% against 0%). Saunders & DeNeefe
   (EMNLP 2024) find that forgetting tracks the fine-tuning set's vocabulary coverage, with target
   coverage against COMET drop at Kendall tau 0.9 across the 5 de-en and 3 en-ja domains (pooled,
   n = 8; checked by the author against the paper, 2026-10-25). A reviewer will say repetitiveness is a proxy for low
   coverage.
2. **Duplicates.** Exact deduplication of the pool is standard (WMT18, Koehn et al. 2018), and
   Waldendorf et al. 2025 remove near-duplicates. The repetitive half's 8.45% duplicate sources may
   be what does the damage.
3. **Q2 is unexplained.** The diverse half has 58% of the word types of random UN text of the same
   size and length, so vocabulary is the obvious suspect. But measured since E0.5 (vocab memo), QE
   selection inside UN also changes other things: QE itself (0.8990 against 0.8629), word-for-word
   literalness of the French (0.783 against 0.714) and genre (narrative against procedural
   text). E0.5's random UN arm is **not QE-matched** to the halves (0.8629 against 0.8990 and
   0.8993). About a quarter of its rows also contain an 8-gram that recurs within its own parent,
   the same-size random set `ft_random` (`rep_rand` below, as `e05_build.py` computes it), so it
   never held repetition fixed.

E0.6 builds six new sets beside E0.5's three UN sets (nine sets in total; derived: 3 + 6) so
that each strand can be varied with one other strand held fixed, and `div_narrow_dd` against
`rep_dedup` holds coverage and exact duplicates fixed together;
none of the three C1 contrasts matches French-side features such as literalness or recurring French 8-grams
(vocab memo); and the contrast S defined below does not separate QE level, literalness and genre.
The repetitive half stays a bundle that E0.6, as designed, does not fully separate.

**Design: nine sets (derived: 3 anchors + 6 new), five seeds, one machine.** Every set is UN text
only.

| set | built from (exact rules below) | rows | role |
| --- | --- | --- | --- |
| `ft_un_div` | E0.5's file, unchanged (sha256 pinned) | 214,489 | anchor |
| `ft_un_rep` | E0.5's file, unchanged | 214,489 | anchor |
| `ft_un_random` | E0.5's file, unchanged | 214,489 | anchor, bridge to E0.5's Q2 |
| `R0` | random UN rows of `ft_random` that contain no repeated 8-gram | 214,489 | clean random control |
| `A_narrow` | R0's pool, narrowed to the diverse half's vocabulary size | 214,489 | vocabulary-capped random set (narrower vocabulary, plus whatever else the caps and the nearest-neighbour rarest-word matching change) |
| `div_narrow` | the diverse UN candidates, narrowed to `ft_un_rep`'s coverage | 214,489 | coverage control for `ft_un_rep` |
| `rep_dedup` | the repetitive UN candidates with duplicate sources removed | 198,333 | duplicates control |
| `div_dd` | the diverse side of `rep_dedup`'s length matching | 198,333 | partner of `rep_dedup` |
| `div_narrow_dd` | the diverse UN candidates, narrowed to `rep_dedup`'s coverage at `rep_dedup`'s histogram | 198,333 | coverage-and-duplicates control for `rep_dedup` |

On disk and in the run scripts the six new sets are named `ft_un_r0` (`R0`), `ft_un_a_narrow`
(`A_narrow`), `ft_un_div_narrow` (`div_narrow`), `ft_un_rep_dedup` (`rep_dedup`), `ft_un_div_dd`
(`div_dd`) and `ft_un_div_narrow_dd` (`div_narrow_dd`); the three anchors keep their names.

All 214,489-row sets share one exact source-length histogram, the one E0.5's two UN halves share.
`rep_dedup`, `div_dd` and `div_narrow_dd` share a second histogram of their own. Their size is
198,333 (dry run, 2026-12-05); the build's step 2 cannot change it (see the build rule below).

**Definitions shared by every build.**
- *Tokens:* lowercased `\w+` (`WORD = re.compile(r"\w+", re.UNICODE)`), as in `e04_split.py` and
  `e05_build.py`. Length means the source token count.
- *`rep` (top band):* E0.4's statistic as `e04_split.py`/`e05_build.py` compute it, over the whole
  of `ft_topk` (926,999 rows): per row, the fraction of its 8-grams (blake2b-64 keys) whose count
  over the set is above one. Rows under 8 tokens take `rep = 0`. The median is 0.0.
- *`rep_rand`:* the same statistic computed over the whole of `ft_random` (926,999 rows).
- *Diverse UN candidates:* UN-labelled rows of `ft_topk` with `rep = 0`, 486,475 rows.
  *Repetitive UN candidates:* UN-labelled rows of `ft_topk` with `rep > 0`, 227,406 rows. Source
  labels come from the pinned `ft_topk.source` and `ft_random.source`.
- *`maxrank(row)`:* the pretraining frequency rank of the row's rarest source word. Words are ranked
  by frequency in the v1.1 pretraining corpus (English side, lowercased `\w+`), 0 for the most
  frequent, with ties broken by first occurrence in corpus order. A word never seen in pretraining
  takes rank 10^7, and an empty row takes 0 (as `vocab/a5.py`).
- *Exact-histogram random draw* (E0.5's `match_random`): for every source length L, exactly as many
  rows as the target histogram has at L, drawn at random within the bucket with
  `random.Random(42)`, lengths in ascending order. **Any short bucket stops the build.**
- *Stratified length matching* (E0.4's rule, `e04_split.py`): bucket both sides by source length
  and take `min(n_A(L), n_B(L))` rows from each side, at random within the bucket, seed 42, built in
  ascending row order on both sides, as `e05_build.py` built E0.5's UN halves. `e04_split.py`
  orders the repetitive side by `rep`, and that order does not reproduce `ft_un_rep` (checked by
  rebuilding the UN split from the pinned inputs on the Mac, Python 3.14.3).
- *Source word types:* distinct source tokens in the set (`e05_build.py`, `lexicon()`).
  *French word types:* distinct French tokens in the first B French tokens of the set, with rows
  taken in a `random.Random(0)` shuffle (as `vocab/common.py`, `types_at()`); a set with fewer than
  B French tokens stops the build. For the 214,489-row sets B = 6,500,000; the smallest anchor,
  `ft_un_rep`, has 6,576,020 French tokens (counted on E0.5's file), a margin of about 1.2%. For
  the 198,333-row histogram (`rep_dedup`, `div_dd` and `div_narrow_dd`) 6.5M is
  out of reach: the dry run (2026-12-05) counts 6,131,873 (`rep_dedup`), 6,219,966 (`div_dd`) and
  6,229,366 (`div_narrow_dd`) French tokens (descriptive; the earlier
  *derived* "about 6.08M" underestimated them, build spec A23). A lower
  B = 6,000,000 is applied to all three sets on that histogram. Both
  budgets are checked (dry run, 2026-12-05: every set's French tokens are above its budget).
- *Duplicate sources:* `1 − (distinct source strings / rows)`, on the raw source line
  (`e05_build.py`, `duplicate_source_fraction`).

**How each new set is built.**

- **`R0`.** The pool is the UN-labelled rows of `ft_random` with `rep_rand = 0`: 450,709 rows with
  91,142 source word types. Draw `ft_un_div`'s exact histogram from it at random (seed 42). The
  tightest bucket holds 1.203x what is needed. R0 has no repeated source 8-gram and no duplicate
  source by construction: its histogram has no rows under 8 tokens, and a duplicate source of 8 or
  more tokens has `rep_rand > 0`.
- **`A_narrow`.**
  1. Count source and French word frequencies over R0's pool (450,709 rows, in ascending row order,
     ties broken by first occurrence).
  2. Keep only the pool rows whose source words are all among the 42,000 most frequent source words
     and whose French words are all among the 58,000 most frequent French words. This leaves 402,010
     rows.
  3. Within each source length L, every `ft_un_div` row takes the unused pool row with the nearest
     `log(1 + maxrank)`. The rule is `vocab/a8_lib.py`, `nn_match()`:
     - each pool row gets a tie-breaking key from `random.Random(42).random()`, drawn in ascending
       row order;
     - target rows are processed in decreasing distance from the median pool key at that length;
     - where the lower and upper neighbours are equally near, the lower one is taken;
     - a pool smaller than its targets at any length stops the build.
  4. Caps: 42,000 / 58,000 as built (Decision 3). They were tuned once,
     before any run, to the diverse half's 33,874 source and 43,021 French types.
- **`div_narrow`.** The candidates are the diverse UN candidates (486,475 rows). The target is
  `ft_un_rep`'s exact length histogram and its coverage: 25,134 source word types and 32,684 French
  word types at B = 6,500,000 French tokens (Decision 1(b)), tolerance ±2% on both sides. The rule
  is rule c2 (Decision 2; `phase0/next/e06_build_spec.md` §6.5):
  1. order candidates within each length bucket, ascending, by
     `((1 − λ) · log(1 + maxrank_en) + λ · log(1 + maxrank_fr), u, row)`, where `maxrank_en` and
     `maxrank_fr` are the pretraining ranks of the row's rarest source word (from
     `train.clean.en`) and rarest French word (from `train.clean.fr`, pinned `b0a6ba91…`) under
     one convention for both sides (a word unseen in pretraining has rank 10^7; a row with no
     tokens has 0), and `u` is a tie key drawn once per candidate (seed 42; spec G8a);
  2. within each length bucket holding n_L candidates, of which the histogram needs h_L, keep the
     first m_L = h_L + ⌊k (n_L − h_L) / K⌋ candidates of that order (k ∈ {0, …, K}, q = k/K: the
     share of the surplus candidates kept, so q = 1 is a random draw at the histogram and q = 0
     takes the h_L candidates whose rarest words are most frequent), and draw h_L of them at
     random (seed 42, fresh at each grid point; spec G8b), matching `ft_un_rep`'s exact length
     histogram;
  3. search the grid K = 200 (q in steps of 0.005) × λ ∈ {0, 0.05, …, 1} for the pair (q, λ) that
     minimises the larger of the two relative type differences from the target (source and French
     word types), breaking ties to the larger q, then the smaller λ. If no pair brings both within
     ±2%, the build stops.

  Measured (dry run, 2026-12-05): at `ft_un_rep`'s histogram, 30,197 rows are forced (every
  bucket of 36 or more tokens holds no more diverse candidates than it needs, so any rule must
  take all 30,197 of those rows, shared with `ft_un_div`, and narrowing acts only on shorter
  rows). Under rule c2 with Decision 1(b), `div_narrow` reaches −0.3% / +0.3% from the target
  (25,068 source / 32,773 French types; k = 145, q = 0.725, λ = 0.55), keeps mean QE at 0.8990
  (`ft_un_div`'s), and shares 126,893 of its 214,489 rows with `ft_un_div` (the 30,197 forced rows
  among them). In the 2026-10-19 feasibility check (`e06_build.py --feasibility`,
  `phase0/next/e06_feasibility/`), the (c) family ran from 21,158 source types (q = 0) to 33,858
  (q = 1, equal to a random draw at the histogram); the earlier 20,284 and 34,070 had no script
  and are not reproduced.
  `div_narrow` has no repeated source 8-gram by construction, since every candidate has `rep = 0`
  over the whole band.
- **`rep_dedup` and `div_dd`.**
  1. Take the repetitive UN candidates (227,406 rows) in `ft_topk` file order and drop every row
     whose raw source string already occurred earlier in that list, so the first occurrence is kept.
     This leaves 207,561 rows (19,845 removed, *derived*).
  2. Apply the same rule to the diverse UN candidates, and record the count. It can remove only rows
     under 8 tokens: a duplicate source of 8 or more tokens shares all its 8-grams and so has
     `rep > 0`. The repetitive side has no rows under 8 tokens, so step 3 takes nothing from those
     buckets (`e04_split.py` skips an empty bucket without drawing), and step 2 cannot change
     step 3's result. (Dry run, 2026-12-05: step 2 removes 252 rows, all of 3-7 tokens, and 0 rows
     of 8 or more tokens.)
  3. Apply stratified length matching between the two lists, both in ascending row order (the
     definition above). This gives 198,333 rows per side:
     `rep_dedup` is the repetitive side and `div_dd` the diverse side (dry run, 2026-12-05; step 2
     removes 0 rows of 8 or more tokens and so cannot change it, as the argument in step 2 says).
  4. `rep` is not recomputed after deduplication. The rows stay "repetitive" by the whole-band
     statistic, and what remains is measured as `rep_dedup`'s mean `rep` (the whole-band
     statistic, as in `ft_un_rep`'s 0.433). The feasibility file's 0.379 and 25,296 source word types are a
     feasibility draw, unrecorded (no script for it was found), and are not used. The dry run
     (2026-12-05; 5,242,970 source words per side) gives mean `rep` 0.378 and 25,256 source word
     types for `rep_dedup`, and 33,098 for `div_dd`.
- **`div_narrow_dd`.** `div_narrow`'s rule (rule c2, Decision 2), with `rep_dedup` in place of
  `ft_un_rep` (Decision 5(b)): the diverse UN candidates, matched to `rep_dedup`'s exact length
  histogram (198,333 rows) and to its coverage — source word types and French word types at the
  lower budget B = 6,000,000 (Decision 1(b); target 25,256 source types and 32,562 French types,
  dry run, 2026-12-05) — within ±2% on both sides, or the build stops. Measured under rule c2 with
  Decision 1(b) (dry run, 2026-12-05): −0.2% / +0.3% from target (25,206 source / 32,651 French
  types; k = 161, q = 0.805, λ = 0.6; 25,238 forced rows; mean QE 0.8990; 6,229,366 French tokens;
  full properties in the table below). `div_narrow_dd`
  has no repeated source 8-gram by construction, since every candidate has `rep = 0` over the whole
  band.
- **Random draws keep top-band rows** at their base rate (E0.5's rule). The share of rows at or
  above the top-band threshold (QE ≥ 0.8959) is 9.1% in R0 and 11.7% in A_narrow. The manifest
  counts the exact overlap of every set with `ft_topk` and with each anchor. For example,
  A_narrow shares 136,916 rows with R0 (dry run, 2026-12-05; the vocab memo prints it as "136,9k
  rows").

**Inputs are pinned.** The build refuses inputs whose sha256 differs from:
- `ft_topk.{en,fr,source}` and `ft_random.{en,fr,source}`: the six E0.5 pins in `e05_build.py`
  (`787339d0…`, `22263da1…`, `a4ad4586…`, `937d4d4a…`, `382e0de5…`, `fd675a19…`);
- `heldout_un.{en,fr}` (2,000 rows): `f70e725eae9972899b6129f6acf123ed5421021b2f5ba81bb165a6928e858bbc`,
  `7daf654fa37cca653cbc9724c77ee721384a406e3ca3e6469a2a847b66b729ab`;
- the three anchor files, by the sha256 recorded in E0.5's manifest
  (`~/mt_local/phase0_final/e05_results/data/phase0_e05/manifest.json`):
  - `ft_un_div.en` `51d9ec1157c58591a7b25b2a1bde52e9dc93342a34c55e55547f0e3857ba94da`,
    `ft_un_div.fr` `1957872adf3f96b8e7fe551eeeae42bbd38f03811511e013f9017b65b954a7e1`;
  - `ft_un_rep.en` `940cde0f051d6b473c55a6771af64900a20c9c52d66e1a4772e18a5bf9cafe68`,
    `ft_un_rep.fr` `9373be1fc7afb86a1b5ebf76d7cb567bde0ef349443ca9c3c6a87c175185edbd`;
  - `ft_un_random.en` `80fa6aea32f342cc43adec8e66063f8f08c20b6e3b66a60b0bfd7baf3e35c59c`,
    `ft_un_random.fr` `1b54a882d989153697417b1f4b2300b81500acac258e29c542776d39a32094c0`;
- the v1.1 pretraining corpus `train.clean.en`, used only for `maxrank` (`7230adc6…`, as the
  feasibility run records it), and its French side `train.clean.fr` (`b0a6ba91…`), set-defining
  under rule c2 (Decision 2).

Dry run pins (2026-12-05):
- dry run manifest (`dryrun_20261205/dry_run_manifest.json`): sha256
  `89dc68796dc324f9c52f1c0faa1fb825cb73bbc377ebdc06ad64cd7e13e625d9`;
- decisions file (`phase0/e06_decisions.json`, recorded in the manifest): sha256
  `3d0d016bf4f0378e0aa39b8af128689a2685445cd30398d89c8317bdfdbc7602`;
- rule c2 chosen points: `div_narrow` at k = 145, q = 0.725, λ = 0.55 (exact maximum relative
  deviation `89/32684`); `div_narrow_dd` at k = 161, q = 0.805, λ = 0.6 (exact maximum relative
  deviation `89/32562`);
- the box build (Python 3.12.15, Unicode 15.0.0; Decision 10) must reproduce the sha256 of every
  file listed in that manifest (the set files, their index files and `heldout_un`; not the
  manifest's own sha256, which also records the interpreter). On any difference the build stops,
  writes nothing, and no run starts; `phase0/e06_run.sh` also refuses a decisions file or a
  dry-run manifest whose sha256 is not the one above. The dry run itself ran on Unicode 16.0.0;
  to check that the two Unicode versions give the same sets, the production build was run on
  2026-12-06 under Python 3.12.15 / Unicode 15.0.0 (arm64, numpy 2.4.5) with
  `--expect-sha256-from` this manifest: it reproduced every file and `--verify` passed (2,300 s;
  the build is not the run of record, which is made on the training box).

**As a fail-closed check, the build recomputes E0.5's UN split from the pinned inputs and must
reproduce `ft_un_div` and `ft_un_rep` byte for byte.** It uses the stratified matching defined
above, in ascending row order; `e04_split.py`'s order reproduces `ft_un_div` but not `ft_un_rep`.
If the check fails, either the build departs from that definition or the interpreter's Unicode
tables differ from the box's 3.12.15, and the build stops. The build script also reproduced
the scratch index files `vocab/R0.npy` and `vocab/A_narrow_42_58.npy` row for row (214,489 rows
each) on the reference interpreter (Python 3.14.3, Unicode 16.0.0, arm64) from the pinned inputs:
`e06_build.py --reproduce-check`, 2026-12-06, log in `phase0/next/e06_dryrun_20261205/`.

**Runs.** 9 sets x seeds **42, 1, 2, 3, 4** = 45 runs (derived: 9 x 5), on one machine in one
session. Every run uses:
- lr_scale 1.0 and spike guard off (D9);
- the final checkpoint with `--keep-last 1` (E0.4's recorded deviation from D8, kept for
  comparability);
- the same v1.1 averaged base checkpoint and the same 10,000 steps (including the 198,333-row sets;
  Decision 8);
- the same evaluation: newstest2014 (deciding) and heldout_un (reported only), beam 5, length
  penalty 1.0, `--max-src-tokens 254`, plus FLORES+ devtest (reported only; the author handles
  its access terms and no script handles credentials; the text files decoded are the ones pinned
  in Decision 11); the evaluation writes every system's decoded outputs with their sha256
  (`phase0/e06_decode.py`), from which the secondary metrics of Decision 11 (chrF, chrF++,
  MetricX-24, COMET-22 flagged, and ForgetGenUse) are computed.

At 10,000 steps the 214,489-row sets make 9.0 passes (PROTOCOL "E0.5"; the vocab memo's "about 11"
disagrees and is not used) and the three 198,333-row sets about 9.7 (derived: 192 x 10,000 / 198,333).
The baseline is re-evaluated on the new box and recorded beside E0.4's and E0.5's 35.31 / 46.83. A
difference is reported, not a stop, because every contrast is within this one batch.

**Why five seeds.** E0.5's UN seed sds were 0.11-0.14 BLEU, and its rule could call gaps of 0.18
(Q1) and 0.19 (Q2). At a seed sd of about 0.13 the vocab memo puts the 80%-power gap at about 0.26
BLEU with five seeds and about 0.17 with ten. If narrowness is the cause, the vocab memo expects N
to be about the whole R0 − `ft_un_div` gap: at least E0.5's 0.58 BLEU, and probably more, because
R0 has no repetitive rows. A gap near 0.2 BLEU is about a coin flip, and gaps below about 0.26
BLEU have less than 80% power. Seeds may not be added after results exist.

**Measured on the sets before any run** (Mac, real data; the run of record is built where it
trains). The earlier feasibility file (`phase0/next/e06_feasibility.md`, headed "measured
2026-10-17", first committed 2026-10-17 05:13 UTC in 6c57513) is superseded for every cell
below. Every cell below is from the dry run of 2026-12-05 of the
fail-closed build with the chosen decisions (replacing the 2026-10-19 `e06_build.py --feasibility`
cells).

| set | rows | source word types | French types @B (6.5M; 6.0M for the 198,333-row sets) | source repeated-8-gram share | duplicate sources | QE mean | literalness | source in pretraining | pair in pretraining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ft_un_div` | 214,489 | 33,874 | 43,021 | 0.000 | 0.00% | 0.8990 | 0.783 | 36.8% | 36.7% |
| `ft_un_rep` | 214,489 | 25,134 | 32,684 | 0.433 | 8.45% | 0.8993 | 0.810 | 38.3% | 36.7% |
| `ft_un_random` | 214,489 | 58,441 | 69,320 | 0.087 | 0.23% | 0.8629 | 0.714 | 38.9% | 37.9% |
| `R0` | 214,489 | 62,000 | 72,574 | 0 | 0 | 0.8613 | 0.693 | 38.2% | 37.7% |
| `A_narrow` | 214,489 | 33,562 | 43,703 | 0 | 0 | 0.8664 | 0.698 | 38.3% (the vocab memo printed 38.2%) | 37.8% |
| `div_narrow` | 214,489 | 25,068 (rule c2, Decision 1(b); target 25,134 ±2%) | 32,773 (target 32,684 ±2%) | 0 by construction | 0 by construction | 0.8990 | 0.784 | 37.1% | 37.1% |
| `rep_dedup` | 198,333 | 25,256 (Decision 4(a); the unrecorded feasibility draw's 25,296 is not used) | 32,562 at B = 6,000,000 | 0.378 (the unrecorded draw's 0.379 is not used) | 0.00% | 0.8993 | 0.811 | 37.3% | 36.7% |
| `div_dd` | 198,333 | 33,098 | 41,813 at B = 6,000,000 | 0 by construction | 0 by construction | 0.8990 | 0.783 | 36.9% | 36.9% |
| `div_narrow_dd` | 198,333 | 25,206 (rule c2, Decision 1(b); target 25,256 ±2%; k = 161, q = 0.805, λ = 0.6) | 32,651 at B = 6,000,000 (target 32,562 ±2%) | 0 by construction | 0 by construction | 0.8990 | 0.784 | 37.2% | 37.1% |

Every cell in the table above is from the dry run of 2026-12-05 unless marked otherwise.

Notes on the table:
- "Pair in pretraining" is E0.5's exact-pair measure and "source in pretraining" is the vocab memo's
  normalised-source measure. They are different statistics.
- "Literalness" is the vocab memo's word-for-word measure (a Dice dictionary from 1.5M pretraining
  pairs, 5-character prefix match). It is good for ranking and crude as an absolute value.
- `rep_dedup`'s, `div_dd`'s and `div_narrow_dd`'s types are counted over 5,242,970 source words
  each (shared source-length histogram), fewer than the 214,489-row sets', so they are comparable
  with each other but not directly with `ft_un_rep`'s.
- Additional pre-tag descriptive covariates (N1 n-gram TTR/recurrence/entropy, N2 bigram-coverage
  filter shares, and Decision 1 subword coverage) are defined and tabulated under *Descriptive
  covariates computed before the tag* below.

What follows from the table, and bears on how the outcomes may be read:
- **A_narrow narrows the vocabulary and leaves the measured QE-linked properties at the random
  level.** Its source types are within 0.9% of the diverse half's and its French types within 1.6%
  (*derived*). On per-row rarest-word rank it cannot be told apart from the diverse half (AUC
  0.505). Its QE (0.866 against 0.861), literalness (0.698 against 0.693), list-item rows (5.1%
  against 5.1%) and news-likeness of the words (−0.489 against −0.481) stay at R0's level, against
  the diverse half's 0.899, 0.783, 1.0% and −0.229. Not everything else is at R0's level: it holds
  more top-band rows (11.7% against 9.1%, below), and its French recurs somewhat more than R0's (N1, French side, dry run of
  2026-12-05: 4-gram recurrence 0.3744 against R0's 0.3538 and 8-gram recurrence 0.0152 against
  0.0141; the diverse half's are 0.4418 and 0.0218), with 43,703 French types against R0's 72,574.
- **S is a lump.** S lumps together QE level, more literal and more formulaic French, and the
  narrative-against-procedural genre shift. A detected S says QE selection costs something beyond
  source word-type count; it does not rule out narrowing, which S may partly absorb (next point),
  and it does not say which of these does the damage.
- **A_narrow does not lack the same words as the diverse half.** It loses random text's acronyms
  and document codes, while the diverse half lacks procedural words. Its coverage of news-commentary
  v9 tokens seen at least 5 times (95.29) lies between the diverse half's (94.98) and R0's (96.00).
  If narrowness only matters through news words, S may absorb part of a vocabulary effect.
- **Pretraining exposure is close but not equal.** On the source measure it is 38.3% for A_narrow
  and 38.2% for R0 (dry run, 2026-12-05) against 36.8% for the diverse half. This is reported, not matched (Decision 7).
- **The `ft_un_rep` against `div_narrow` pair also differs in exact duplicates** (8.45% against 0%
  by construction), and in French-side features (the repetitive half has a repeated French
  8-gram in 79.7% of rows against 23.0% for the diverse half, and literalness 0.810 against 0.783,
  vocab memo; for `div_narrow` under rule c2 with Decision 1(b), the dry run of 2026-12-05 gives
  literalness 0.784 and French 8-gram recurrence under N1 of 0.0230, against 0.3538 for `ft_un_rep`
  and 0.0218 for `ft_un_div`, full n = 1, 2, 3, 4, 8 in the N1 table below), and in
  whatever choosing rows by their rarest word's frequency shifts. The `rep_dedup` against `div_dd`
  pair is not coverage-matched (25,256 against 33,098 source types; dry run, 2026-12-05) and
  differs in literalness (0.811 against 0.783; dry run, 2026-12-05); under N1, French 8-gram
  recurrence is 0.2777 for `rep_dedup` against 0.0209 for `div_dd` (full n = 1, 2, 3, 4, 8 in the
  N1 table below; dry run, 2026-12-05). The ninth set `div_narrow_dd` against `rep_dedup`
  (Decision 5(b)) is the one pair that holds both coverage (Decision 1(b)) and exact duplicates
  fixed while repetition varies, leaving French-side features and rarest-word selection's side
  effects free.
- **Two pre-tag checks, both CPU work on the Mac** (Decision 16). Both checks were run on
  2026-12-05 from the dry run's files (`measure_20261205/measure_report.json`). The
  vocabulary was measured in `\w+` word types and the model sees SentencePiece pieces, so
  piece-type counts and piece-frequency profiles of every set were measured. The SentencePiece
  model is the one the HF release `euswbnix/transformer-wmt14-enfr-base` ships, byte-identical to the
  original machine's `spm_enfr_v1_fixed.model` (sha256
  `d1c10ea80fb95984f3f240b3579c87a16313b77aa9bc103ca0d6a0e06672a561`, checked by the build;
  `phase0/README.md`, "Findings from the original training machine", item 4); the dry run's
  counts ran with sentencepiece 0.2.2, as the 2026-10-19 counts did. News coverage above used news-commentary as a
  proxy because newstest2014 was not on the Mac when it was measured (only the WMT14 training shards were, in
  `~/mt_local/hf_wmt14/`; checked 2026-10-16). The pinned newstest2014 is the training-box copy,
  Machine_translation `data_enfr_v1/test.{en,fr}` (sha256 `967dca93…` / `82526d36…`, equal to
  E0.5's BLEU cache), copied to the M5 Max for the 2026-10-19 ForgetGenUse run; it replaces the planned fetch from
  `wmt/wmt14@b199e406`. newstest2014 was measured descriptively (dry run, 2026-12-05; coverage table below), but **no test set may be used to define or tune any set** (Decision 16: the
  newstest2014 check is descriptive only and cannot change any set, cap, tolerance or rule).

*Piece-level applied-token imbalance of each contrast pair* (dry run, 2026-12-05):

| contrast | a | b | source imbalance | more source tokens | target imbalance | more target tokens | source piece types a / b | target piece types a / b |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | `R0` | `A_narrow` | 2.51% | `R0` | 1.85% | `R0` | 20,958 / 19,410 | 24,471 / 22,283 |
| S | `A_narrow` | `ft_un_div` | 1.22% | `A_narrow` | 1.79% | `A_narrow` | 19,410 / 18,576 | 22,283 / 20,307 |
| C1-beyond-coverage | `div_narrow` | `ft_un_rep` | 0.32% | `div_narrow` | 1.42% | `div_narrow` | 17,864 / 17,310 | 19,426 / 18,979 |
| C1-beyond-duplicates | `div_dd` | `rep_dedup` | 1.37% | `div_dd` | 2.44% | `div_dd` | 18,529 / 17,347 | 20,221 / 18,993 |
| C1-beyond-both | `div_narrow_dd` | `rep_dedup` | 0.48% | `div_narrow_dd` | 1.79% | `div_narrow_dd` | 17,854 / 17,347 | 19,426 / 18,993 |
| P | `R0` | `ft_un_div` | 3.76% | `R0` | 3.67% | `R0` | 20,958 / 18,576 | 24,471 / 20,307 |
| Q1' | `ft_un_div` | `ft_un_rep` | 1.40% | `ft_un_div` | 2.23% | `ft_un_div` | 18,576 / 17,310 | 20,307 / 18,979 |
| Q2' | `ft_un_random` | `ft_un_div` | 3.60% | `ft_un_random` | 2.60% | `ft_un_random` | 20,805 / 18,576 | 24,300 / 20,307 |
| V | `ft_un_div` | `div_narrow` | 1.08% | `ft_un_div` | 0.80% | `ft_un_div` | 18,576 / 17,864 | 20,307 / 19,426 |

*newstest2014 coverage check* (dry run, 2026-12-05; newstest2014 itself: 3,003 lines, 63,666 tokens,
9,267 types). `arms.cover`: % of newstest2014 English `\w+` tokens whose type occurs at least k
times in the set's source (descriptive only; no test set defines a set).

| set | newstest2014 coverage k1 / k5 / k20 |
| --- | --- |
| `ft_un_div` | 93.96 / 90.18 / 85.62 |
| `ft_un_rep` | 91.83 / 87.99 / 83.33 |
| `ft_un_random` | 95.76 / 92.23 / 87.36 |
| `R0` | 96.09 / 92.68 / 88.08 |
| `A_narrow` | 94.64 / 91.51 / 87.16 |
| `div_narrow` | 93.25 / 89.70 / 85.26 |
| `rep_dedup` | 91.86 / 87.79 / 83.06 |
| `div_dd` | 93.97 / 90.04 / 85.39 |
| `div_narrow_dd` | 93.30 / 89.60 / 85.10 |

**The contrasts.** Each is a BLEU difference on newstest2014, oriented so that a positive value is
the registered direction:

| contrast | definition | positive means |
| --- | --- | --- |
| **N** | BLEU(`R0`) − BLEU(`A_narrow`) | the vocabulary-capped random set costs (narrower vocabulary, plus whatever else the caps and the nearest-neighbour rarest-word matching change) |
| **S** | BLEU(`A_narrow`) − BLEU(`ft_un_div`) | the rest of QE selection costs |
| **C1-beyond-coverage** | BLEU(`div_narrow`) − BLEU(`ft_un_rep`) | the repetitive half costs beyond coverage measured in word types (duplicates, French-side features, rarest-word selection's side effects and the about 3% residual in subword coverage left free) |
| **C1-beyond-duplicates** | BLEU(`div_dd`) − BLEU(`rep_dedup`) | the repetitive side costs beyond exact duplicates (vocabulary and French-side features left free) |
| **C1-beyond-both** | BLEU(`div_narrow_dd`) − BLEU(`rep_dedup`) | the repetitive side costs beyond exact duplicates and the matched coverage measure (word types) together (French-side features, rarest-word selection's side effects and the about 3% residual in subword coverage left free) |
| precondition P | BLEU(`R0`) − BLEU(`ft_un_div`) (= N + S) | there is a gap to divide |
| bridge Q1′ | BLEU(`ft_un_div`) − BLEU(`ft_un_rep`) | E0.5's Q1 again |
| bridge Q2′ | BLEU(`ft_un_random`) − BLEU(`ft_un_div`) | E0.5's Q2 again |
| **V** | BLEU(`ft_un_div`) − BLEU(`div_narrow`) | narrowing the repetition-free (rep = 0) top-band rows by rarest-word selection costs (smaller vocabulary, plus whatever that selection shifts, such as genre or difficulty) |

**The rule, for every contrast.** E0.5's rule, unchanged. A gap counts only if it exceeds the
seed-noise floor (the larger seed sd of the two sets) *and* is Welch-significant at 0.05,
two-sided, using the exact critical value at the fractional Welch-Satterthwaite df
(`phase0/probe_stats.py`, `contrast()`). Five seeds per set. A contrast that does not clear the
rule is reported as **not detected**, with its bound beside it (`bound` = max(noise, crit × se)).
A null is never read as a finding and is never reported as "equal". The outcomes are applied
by `phase0/e06_report.py` to newstest2014. As in E0.5, there is no correction for multiple contrasts
in the deciding rule (Decision 9); E0.5's simulation put the rule's false-alarm rate at 3.4-4.5%
per contrast, and all six primary contrasts (N, S, C1-beyond-coverage, C1-beyond-duplicates,
C1-beyond-both, and V) are reported together, whatever they say. Beside each of those six primary
contrasts, `phase0/e06_report.py` also prints a Holm column giving its Holm-adjusted Welch p-value
over the six primary contrasts; the Holm column is reported and decides nothing.
Every outcome reading below is the only reading of that outcome, and the one to be registered
with the tag; the plan and the EAMT outline point here.

**Outcomes, stated before the runs.**

*Precondition P.* P = R0 − `ft_un_div` is registered as a contrast here, with the same rule. P
holds if it is detected in the registered direction (R0 above `ft_un_div`). If P is not detected
(reported with its bound) or reversed (reported by direction alone), then N and S are reported by
their letters alone and no reading of N or S is offered: there is no gap to divide.

*N — does capping random text's vocabulary cost?*
- **N+, detected (A_narrow below R0).** The vocabulary-capped random set costs news BLEU: narrower
  vocabulary, plus whatever else the caps and the nearest-neighbour rarest-word matching change. Its measured QE, literalness and genre stay at
  the random level, but its French recurs somewhat more than R0's (N1: 4-gram recurrence 0.3744
  against 0.3538) and it holds more top-band rows than R0 (11.7% against 9.1%). Narrowness is therefore a candidate part of the gap P; this does
  not show it is the top band's mechanism (A_narrow lacks different words from the diverse half
  and is matched on `\w+` types rather than the pieces the model sees). This is consistent with
  Saunders & DeNeefe and is credited to them as the hypothesis. A detected N is one of two
  sub-outcomes, by a rule fixed now:
  - **N+ at the full gap:** S is S0 (not detected), and N's 95% Welch interval (N ± crit × se, with
    crit the exact critical value at the fractional df, `probe_stats.py`, `contrast()`) contains
    the observed P of the same batch. N + S = P by construction (*derived*), so this asks that S
    be small against N's precision. The capped set's cost is then consistent with the whole gap
    P; which words are missing, and what else the caps and that matching change, are not tested.
  - **N+ not at the full gap:** N is detected, and either S is not S0 (S+ or S−) or N's interval
    does not contain P. The capped set has a detected cost; the rest of P gets no reading from N, and no
    share wording is used.
- **N0, not detected.** Reported with its bound; no reading about narrowness.
- **N−, A_narrow is better.** Reported by direction alone; the cause of Q2 stays open.

*S — does the rest of QE selection cost?*
- **S+, detected.** QE selection costs something beyond source and French word-type counts: QE
  level, literal or formulaic French, genre, source short-n-gram recurrence (N1), pretraining
  exposure (38.3% against 36.8% of sources), or subword coverage (`A_narrow` has 4.5% more source
  and 9.7% more target piece types than `ft_un_div`), which this design does not separate. This does not rule out
  narrowing: A_narrow matches the type count, not which words are missing, so S may partly absorb a
  vocabulary effect. The follow-up is the vocab memo's Design C (the literal/free split of the top
  band, 107,227 rows per half), which separates only literalness (vocab memo risk 4); it is WMT 2027
  work, registered separately, not part of E0.6.
- **S0, not detected.** Reported with its bound; no reading.
- **S−, the diverse half is better than A_narrow.** Reported by direction alone; no reading.

*Joint readings* (only if P holds, and only if Q2′ holds; see *Bridges*):
- N+ at the full gap (which requires S0): the capped set's cost is consistent with the whole gap
  P; no remaining cost is detected (S's bound printed); which words are missing, and what else the
  caps and that matching change, are not tested.
- N+ not at the full gap and S0: the capped set has a detected cost; the rest of P has no reading,
  and no remaining cost is detected (S's bound printed).
- N0 and S+: the rest of QE selection has a detected cost; N is not detected (bound printed), and
  S may partly absorb a vocabulary effect.
- N+ and S+: both contribute. Each part is reported as a gap with its bound, never as a share.
- N0 and S0: the design could not divide the gap; both bounds are printed.
- N− or S−: each reversed contrast is reported by direction alone; the other is read by its own
  outcome above, and no joint reading is offered.

**No sentence of the form "narrowness explains x% of Q2"** is written. Q2 was measured against
`ft_un_random`, not R0, and the split is coarse at five seeds.

*C1-beyond-coverage — does the repetitive half cost beyond vocabulary coverage?*
- **YES.** The repetitive half is worse than a set with rep = 0 (no repeated source 8-gram) from the top band with the same
  size, length histogram, source and coverage (source word types and French word types at
  B = 6,500,000, within ±2% on both sides; Decision 1(b)). The
  repetitive half, with its exact duplicates and French-side features left free (and whatever
  choosing `div_narrow`'s rows by their rarest word's frequency shifts), costs beyond that coverage
  measure, which answers objection 1 for that measure only. Subword coverage is not held fixed:
  `div_narrow` has 3.2% more source and 2.4% more target piece types than `ft_un_rep`
  (Decision 1), and the YES reading is stated for word-type counts with that residual printed
  beside it. It is not shown that repetition alone does; C1-beyond-duplicates addresses the
  duplicates.
- **NOT DETECTED.** E0.5's Q1 gap cannot be separated from coverage. C1 is then written as "the
  repetitive half, which is also lexically narrower", and coverage (Saunders & DeNeefe) is stated as
  an account this design cannot rule out. As PROTOCOL's E0.5 NO branch did, any text that reads
  Q1's gap as repetition rather than the bundle is corrected in `phase0/README.md` and wherever
  else it has been written.
- **REVERSED.** The diverse set at the repetitive half's vocabulary size is worse. Reported by
  direction alone; no reading in terms of repetition, coverage or duplicates.

*C1-beyond-duplicates — does the gap survive removing exact duplicates?*
- **YES.** The repetitive side without its duplicate sources is still worse than a diverse set
  length-matched to it, with vocabulary and French-side features left free (25,256 against 33,098
  source types; dry run, 2026-12-05). "Just deduplicate", in its exact form, does not remove the
  effect. Near-duplicates are not addressed (they are in W4).
- **NOT DETECTED.** Not detected, with its bound. Repetition's cost cannot be shown once exact
  duplicate sources are removed; this does not show that deduplication suffices (remedies are the
  plan's W4).
- **REVERSED.** The diverse partner is worse. This is reported, and no reading about repetition is
  offered.

*C1-beyond-both — does the gap survive removing exact duplicates and matching coverage together?*
- **YES.** The repetitive side without its duplicate sources is still worse than a diverse set of
  the same size, length histogram, source and coverage (source word types and French word types at
  B = 6,000,000, within ±2% on both sides; Decision 1(b)). It costs
  beyond exact duplicates and that coverage measure together, with French-side features and
  whatever rarest-word selection shifts left free. Subword coverage is not held fixed
  (`div_narrow_dd` has 2.9% more source and 2.3% more target piece types than `rep_dedup`;
  Decision 1), and the YES reading is stated for word-type counts with that residual printed
  beside it. It is not shown that repetition alone does.
- **NOT DETECTED.** Not detected, with its bound; no reading.
- **REVERSED.** Reported by direction alone; no reading.

If both C1-beyond-coverage and C1-beyond-duplicates are YES, neither strand alone explains the
gap: the repetitive side costs more beyond coverage (with duplicates present) and beyond exact
duplicates (with coverage not matched). C1-beyond-both is reported beside the two, by its own
outcome above, whatever they show; it is the only contrast that holds both fixed, and no reading
combines it with the other two beyond what each states.

*V — does narrowing the repetition-free top-band rows by rarest-word selection cost?* (Decision 18;
`ft_un_div` and `div_narrow` share 126,893 of their 214,489 rows under rule c2 (dry run,
2026-12-05), including all 30,197 rows of 36 or more tokens, so V compares the two sets only on
their shorter rows.)
- **DETECTED** (`div_narrow` below `ft_un_div`): narrowing the non-repetitive half's vocabulary by
  rarest-word selection (which may also shift genre or difficulty) cost BLEU. It does not show
  that vocabulary size did. C1-beyond-coverage is reported beside it by its own outcome (YES, NOT
  DETECTED with its bound, or REVERSED by direction alone; by its verdict label alone if Q1′
  fails), and neither account is called the leading one.
- **NOT DETECTED.** Reported with its bound and no reading.
- **REVERSED.** Reported by direction alone.

*Bridges.* Q1′ and Q2′ replicate E0.5 if they are detected in the registered (positive)
direction. A bridge that is not detected is reported with its bound, and one that is reversed by
direction alone; in both cases it has failed. They are never pooled with E0.5's numbers. If Q1′
fails on the new box, the C1 contrasts (C1-beyond-coverage, C1-beyond-duplicates and
C1-beyond-both) are reported by their verdict labels alone (YES, NOT DETECTED with its bound, or
REVERSED) and no reading is offered. If Q2′ fails, N and S are likewise reported
by their letters alone: no Joint reading (not even as a division of P) and no reading about the
cause of E0.5's Q2, as PROTOCOL's E0.5 reports Q2 "by its letter alone" when Q1 is NO or
REVERSED. The stricter of the two possible rules is registered because the anchor that failed is
`ft_un_div`'s gap to random UN text, the gap N and S were built to explain. V is gated by
neither bridge: both of its sets have rep = 0 and its reading makes no reference to E0.5's
gaps. E0.6-LR (registered separately, below) is not part of these contrasts, and neither
experiment changes any of the other's readings: a bridge that fails here gates nothing in E0.6-LR.

*Reported and deciding nothing:*
- R0 against `ft_un_random`: does removing repeated rows from random text matter? (Both `R0` and
  `ft_un_random` are reported; Decision 14.)
- A_narrow against `ft_un_random`.
- All nine sets on heldout_un. One reading is stated now, on one detected contrast only (E0.5:
  `ft_un_div` 44.72 against `ft_un_random` 47.03; R0 was not run): if `ft_un_div` is detected
  below A_narrow in domain (by the rule above), the in-domain loss is not explained by source
  word-type count alone, since the two sets match on it. Subword coverage, in-domain coverage and
  genre or style all remain open, since
  A_narrow differs from `ft_un_div` in both (held-out UN tokens seen at least 5 times: A_narrow
  98.55%, R0 98.85%, `ft_un_div` 97.75%, vocab memo). Any other outcome of that contrast gets no
  reading. A_narrow against R0 in domain is reported by its verdict and bound, with no reading.
  The vocab memo's "genre or style, not vocabulary" is not used. This is offered only as a
  reading, never as a verdict.
- Any comparison across the two histograms (for example `rep_dedup` against `ft_un_rep`). These
  sets differ in rows and therefore in passes, so such comparisons are descriptive only.
- Each contrast's gap at the trainer's intermediate dev evaluations (the dev-BLEU curve the token
  rule below already uses; logged every 1,000 steps, ten points per run in E0.5's logs, so no
  extra checkpoint is kept). Waldendorf et al. (App. G.2) report filtering effects shrinking with
  more updates, so a reviewer will ask whether the 10,000-step gap is stable. The deciding
  checkpoint stays the final one.
- The Holm column in `phase0/e06_report.py`: beside each of the six primary contrasts (N, S,
  C1-beyond-coverage, C1-beyond-duplicates, C1-beyond-both, V), its Holm-adjusted Welch p-value
  over those six contrasts (Decision 9).
- The secondary metrics and second test set of Decision 11: chrF, chrF++ (chrF with word order 2),
  MetricX-24, COMET-22 (flagged: same family as the selector) and ForgetGenUse on newstest2014,
  plus FLORES+ devtest (sentence-level, 1,012 sentences) as the second out-of-domain en-fr test
  set. All are computed from every system's saved decoded outputs (written with their sha256) and
  decide nothing; BLEU on newstest2014 stays the deciding measure.
- The pre-tag descriptive covariates (N1, N2, subword coverage of Decision 1, normalised-source
  deduplication rates of Decision 4(b)) and the descriptive newstest2014 coverage check of
  Decision 16.

**Tokens.** Equal steps means equal sentence pairs, so the arms of each contrast make the same
number of passes over the same number of rows. Tokens differ because the texts differ (in E0.5 the
Q1 pair differed by 2.15% in applied tokens and the Q2 pair by 2.42%). The E0.5 rule applies
unchanged (`e05_report.py`'s computation, carried into `e06_report.py`). For each contrast the
report prints:
- the applied-token imbalance: each set's applied target tokens (the trainer's exact counts,
  averaged over its five runs), as |a − b| divided by their mean;
- which set got more tokens;
- a bound on its worth: the imbalance × the fine-tuning steps × the steeper (larger in absolute
  value) of the two sets' late dev-BLEU slopes. A run's late slope is its dev BLEU at the last
  logged evaluation minus its dev BLEU at the logged evaluation nearest the midpoint of
  fine-tuning, divided by the steps between the two; a set's slope is the mean over its runs.

A bound above the contrast's noise floor adds a "QUALIFIED" note to that contrast's verdict line;
the note changes no verdict and no reading. The piece-level imbalance of
the new pairs, computed on the Mac before the tag with the release's SentencePiece model (dry
run, 2026-12-05; Decision 16; full table above), is (source / target): N 2.51% / 1.85% (more in
`R0`), S 1.22% / 1.79% (more in `A_narrow`), P 3.76% / 3.67% (more in `R0`), C1-beyond-coverage
0.32% / 1.42% (more in `div_narrow`), C1-beyond-duplicates 1.37% / 2.44% (more in `div_dd`),
C1-beyond-both 0.48% / 1.79% (more in `div_narrow_dd`), and V 1.08% / 0.80% (more in
`ft_un_div`).

**Not to be done after seeing results:** more sets, more seeds, other step counts, other caps,
another coverage measure, tolerance or narrowing rule, a different statistic or threshold, another
deciding test set, or any pooling of E0.4's, E0.5's, E0.6-LR's or the lr-1.0 control's numbers
into any contrast or test.

This is E0.6: an explanatory probe, not a gate.

**Cost and what to rent** (training runs; all derived figures marked):
- 45 runs (derived: 9 sets × 5 seeds) on four cards is 12 waves (derived: ceil(45 / 4) = 12).
  E0.5's 30 runs took 8 waves, in 2 h 54 min (174 min) including the 25-minute cache warm-up
  (`phase0/README.md`, 21:24-00:18 UTC), so E0.6 needs roughly 4.1 h by waves (derived: 25 min +
  12 × (174 − 25) / 8 min = 248.5 min ≈ 4.14 h; 16.6 GPU-hours on four cards, derived: 4.14 × 4),
  or 4.4 h at E0.5's 0.39 GPU-hours per run (17.55 GPU-hours, derived: 45 × 0.39; 4.39 h on four
  cards, derived: 17.55 / 4): about 4.1-4.4 h on a 4x RTX 5090 box, about 16.6-17.6 GPU-hours.
- Disk is about 145 GB (derived: 45 runs × 3 GB + 10 GB, by `e05_run.sh`'s estimate).
- At the llm memo's $0.60-0.80 per GPU-hour, E0.6 training is about $10-14 (derived:
  16.6 × $0.60 = $9.96 to 17.55 × $0.80 = $14.04).
- Same rental with E0.6-LR (Decision 17, registered in its own section `tree/prereg_e06_lr.md`):
  E0.6-LR adds 30 runs (derived: 3 × 2 × 5), 8 waves (derived: ceil(30 / 4)), about 11.7 GPU-hours
  (about 12 GPU-hours, derived: 30 × 0.39), about 90 GB incremental disk (derived: 30 × 3 GB), and
  about $7-9 (derived: 11.7 × $0.60 = $7.02 to 11.7 × $0.80 = $9.36), bringing the combined
  training rental to 75 runs (derived: 45 + 30), 20 sequential waves (derived: 12 + 8), about
  28.3-29.3 GPU-hours (derived: 16.6 + 11.7 = 28.3 to 17.55 + 11.7 = 29.25; about 7.1-7.3 h on
  four cards, derived: 28.3 / 4 = 7.08 to 29.25 / 4 = 7.31), about 235 GB disk (derived:
  75 × 3 + 10), and about $17-23 (derived: 28.3 × $0.60 = $16.98 to 29.25 × $0.80 = $23.40). GPU time for MetricX-24 and COMET-22
  scoring (Decision 11) is additional and not estimated in the figures above.

### Descriptive covariates computed before the tag

All covariates in this subsection are computed before the tag, reported alongside the pre-run
measurements, and decide nothing; they match no set and no arm is built from them. Every cell not
already measured in the 2026-10-19 checks was filled from the dry run's set files (2026-12-05).

**N1 — n-gram type/token ratios, recurrence shares and unigram entropy.** Tokens are lowercased
`\w+` (as everywhere in E0.6). For each of the nine sets, and separately for the source side and
the French side:
- for n in {1, 2, 3, 4, 8}: the type/token ratio of n-grams (distinct n-grams / n-gram occurrences;
  a row shorter than n has none);
- for n in {1, 2, 3, 4, 8}: the recurrence share: the fraction of n-gram occurrences whose n-gram
  also occurs in at least one OTHER row of the same set;
- the unigram entropy in bits (Shannon, over the set's token frequencies).

Reason: Decision 1 matches the number of word types only; these show what remains unmatched
(frequency profile, shared word sequences).

*Source side (N1):*

| set | TTR n=1 | TTR n=2 | TTR n=3 | TTR n=4 | TTR n=8 | rec n=1 | rec n=2 | rec n=3 | rec n=4 | rec n=8 | unigram entropy (bits) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ft_un_div` | 0.0060 | 0.1459 | 0.4774 | 0.7610 | 1.0000 | 0.9978 | 0.9083 | 0.6208 | 0.3151 | 0.0000 | 9.692 |
| `ft_un_rep` | 0.0045 | 0.0874 | 0.2725 | 0.4449 | 0.7466 | 0.9988 | 0.9587 | 0.8366 | 0.6968 | 0.3931 | 9.276 |
| `ft_un_random` | 0.0104 | 0.1791 | 0.5098 | 0.7544 | 0.9617 | 0.9951 | 0.8804 | 0.5825 | 0.3161 | 0.0560 | 9.914 |
| `R0` | 0.0111 | 0.1971 | 0.5666 | 0.8314 | 1.0000 | 0.9947 | 0.8661 | 0.5265 | 0.2280 | 0.0000 | 10.035 |
| `A_narrow` | 0.0060 | 0.1756 | 0.5420 | 0.8165 | 1.0000 | 0.9986 | 0.8855 | 0.5536 | 0.2470 | 0.0000 | 9.846 |
| `div_narrow` | 0.0045 | 0.1378 | 0.4664 | 0.7533 | 1.0000 | 0.9987 | 0.9150 | 0.6323 | 0.3246 | 0.0000 | 9.612 |
| `rep_dedup` | 0.0048 | 0.0943 | 0.2947 | 0.4818 | 0.8085 | 0.9986 | 0.9513 | 0.8081 | 0.6451 | 0.2982 | 9.271 |
| `div_dd` | 0.0063 | 0.1492 | 0.4832 | 0.7654 | 1.0000 | 0.9977 | 0.9060 | 0.6154 | 0.3100 | 0.0000 | 9.687 |
| `div_narrow_dd` | 0.0048 | 0.1427 | 0.4750 | 0.7600 | 1.0000 | 0.9987 | 0.9115 | 0.6241 | 0.3168 | 0.0000 | 9.624 |

*French side (N1):*

| set | TTR n=1 | TTR n=2 | TTR n=3 | TTR n=4 | TTR n=8 | rec n=1 | rec n=2 | rec n=3 | rec n=4 | rec n=8 | unigram entropy (bits) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ft_un_div` | 0.0065 | 0.1112 | 0.3719 | 0.6475 | 0.9863 | 0.9977 | 0.9322 | 0.7182 | 0.4418 | 0.0218 | 9.588 |
| `ft_un_rep` | 0.0050 | 0.0741 | 0.2397 | 0.4227 | 0.7668 | 0.9987 | 0.9638 | 0.8529 | 0.7035 | 0.3538 | 9.313 |
| `ft_un_random` | 0.0105 | 0.1372 | 0.4113 | 0.6696 | 0.9544 | 0.9953 | 0.9108 | 0.6783 | 0.4132 | 0.0649 | 9.818 |
| `R0` | 0.0110 | 0.1470 | 0.4455 | 0.7240 | 0.9910 | 0.9950 | 0.9032 | 0.6458 | 0.3538 | 0.0141 | 9.879 |
| `A_narrow` | 0.0066 | 0.1313 | 0.4241 | 0.7066 | 0.9902 | 0.9985 | 0.9172 | 0.6680 | 0.3744 | 0.0152 | 9.728 |
| `div_narrow` | 0.0049 | 0.1042 | 0.3611 | 0.6375 | 0.9855 | 0.9986 | 0.9380 | 0.7288 | 0.4530 | 0.0230 | 9.515 |
| `rep_dedup` | 0.0053 | 0.0793 | 0.2565 | 0.4519 | 0.8156 | 0.9985 | 0.9587 | 0.8329 | 0.6644 | 0.2777 | 9.314 |
| `div_dd` | 0.0068 | 0.1142 | 0.3779 | 0.6534 | 0.9869 | 0.9976 | 0.9302 | 0.7129 | 0.4353 | 0.0209 | 9.585 |
| `div_narrow_dd` | 0.0053 | 0.1085 | 0.3697 | 0.6461 | 0.9863 | 0.9985 | 0.9348 | 0.7209 | 0.4435 | 0.0217 | 9.526 |

**N2 — how many top-band rows a bigram-coverage filter would drop.** Lo et al. (2018) drop, and
Bernier-Colborne & Lo (2019) discount by 20%, a pair whose source side adds no new word bigram to
those of the pairs ranked above it. In our band the QE scores span about 0.896-0.914, so a 20%
discount removes a pair from the band. Measure: rank the 926,999 rows of `ft_topk` by QE score,
highest first, ties in file order; walk down, keeping the set H of source word bigrams (lowercased
`\w+` tokens) seen so far; a row is "flagged" if it has at least one bigram and none is new; rows
with no bigram (under 2 tokens) are counted apart. Report the flagged share: over the band; for UN
and non-UN rows; for rows with `rep > 0` and `rep = 0`; and for each E0.6 set whose rows come from
the band (`ft_un_div`, `ft_un_rep`, `div_narrow`, `rep_dedup`, `div_dd`, `div_narrow_dd`). It
decides nothing and no arm is built from it.

| slice | rows | flagged rows | flagged share | rows with under 2 tokens |
| --- | --- | --- | --- | --- |
| whole `ft_topk` band | 926,999 | 290,372 | 31.32% | 0 |
| UN rows of `ft_topk` | 713,881 | 236,701 | 33.16% | 0 |
| non-UN rows of `ft_topk` | 213,118 | 53,671 | 25.18% | 0 |
| `ft_topk` rows with `rep > 0` | 250,008 | 116,462 | 46.58% | 0 |
| `ft_topk` rows with `rep = 0` | 676,991 | 173,910 | 25.69% | 0 |
| `ft_un_div` | 214,489 | 43,929 | 20.48% | 0 |
| `ft_un_rep` | 214,489 | 103,280 | 48.15% | 0 |
| `div_narrow` | 214,489 | 48,710 | 22.71% | 0 |
| `rep_dedup` | 198,333 | 85,381 | 43.05% | 0 |
| `div_dd` | 198,333 | 40,247 | 20.29% | 0 |
| `div_narrow_dd` | 198,333 | 43,310 | 21.84% | 0 |

**Subword coverage (Decision 1, former option (c); reported covariate, matching nothing).** The
share of the base model's SentencePiece vocabulary (31,996 countable ids of 32,000; `spm_enfr_v1_fixed.model`, sha256
`d1c10ea80fb95984…`) that appears at least once in each set, source and target separately, is
computed for every set before the tag and registered as a reported covariate. Measured on
2026-10-19 (`phase0/next/cpu_items/item1_coverage/`, sentencepiece 0.2.2) for the six E0.5 sets,
`R0` and `A_narrow`: `ft_un_rep` has 17,310 source and 18,979 target piece types, 6.8% (source)
and 6.5% (target) below `ft_un_div` (against 25.8% and 24.0% in word types), and `A_narrow` covers
4.5% more source and 9.7% more target pieces than `ft_un_div` (outside ±2%). Exact piece-type
counts and vocabulary shares for all nine sets are recorded from the dry run:

| set | source piece types | source vocab share | target piece types | target vocab share |
| --- | --- | --- | --- | --- |
| `ft_un_div` | 18,576 | 58.06% | 20,307 | 63.47% |
| `ft_un_rep` | 17,310 | 54.10% | 18,979 | 59.32% |
| `ft_un_random` | 20,805 | 65.02% | 24,300 | 75.95% |
| `R0` | 20,958 | 65.50% | 24,471 | 76.48% |
| `A_narrow` | 19,410 | 60.66% | 22,283 | 69.64% |
| `div_narrow` | 17,864 | 55.83% | 19,426 | 60.71% |
| `rep_dedup` | 17,347 | 54.22% | 18,993 | 59.36% |
| `div_dd` | 18,529 | 57.91% | 20,221 | 63.20% |
| `div_narrow_dd` | 17,854 | 55.80% | 19,426 | 60.71% |

Relative differences in piece types from the dry run of 2026-12-05 (expressed relative to the
repetitive arm in each pair): `div_narrow` against `ft_un_rep` is `(17,864 − 17,310) / 17,310 =
+554 / 17,310 = +3.2%` in source piece types and `(19,426 − 18,979) / 18,979 = +447 / 18,979 =
+2.4%` in target piece types; `div_narrow_dd` against `rep_dedup` is `(17,854 − 17,347) / 17,347
= +507 / 17,347 = +2.9%` in source piece types and `(19,426 − 18,993) / 18,993 = +433 / 18,993 =
+2.3%` in target piece types; beside the same differences for `ft_un_div` against `ft_un_rep`,
`(18,576 − 17,310) / 17,310 = +1,266 / 17,310 = +7.3%` in source piece types and `(20,307 −
18,979) / 18,979 = +1,328 / 18,979 = +7.0%` in target piece types. The author's decision on this
(5 December 2026, after seeing these counts and before any run) is recorded in Decision 1: the
sets stay as built, matching is not redone on pieces, and the remaining differences are reported.

### Decisions (E0.6), taken by the author on 5 December 2026

This is the full list of E0.6 decisions (`eamt2027_outline.md` §9 and `reading_list.md` §3 refer
to these numbers; `phase0/e06_decisions.json` is the machine-readable form for the build).

1. **Coverage measure that `div_narrow` is matched on.** Chosen: option (b) — source *and* French
   word types (French at the fixed budget B: 6,500,000 tokens for the 214,489-row sets and
   6,000,000 for the 198,333-row sets; in the dry run every set's French token count is above its
   budget), tolerance ±2%
   on both sides (no test set may define it);
   subword coverage (former option (c)) is computed for every set before the tag and registered as
   a reported covariate that matches nothing. Measured on 2026-10-19
   (`phase0/next/e06_feasibility/`, `phase0/next/cpu_items/item1_coverage/`): `A_narrow` as built
   satisfies −0.9% / +1.6%, `div_narrow` under (b) with rule c2 reaches −0.3% / +0.3% (25,068 /
   32,773), and for the reported subword covariate `ft_un_rep` has 17,310 source and 18,979 target
   piece types (6.8% source and 6.5% target below `ft_un_div`, against 25.8% and 24.0% in word
   types) while `A_narrow` covers 4.5% more source and 9.7% more target pieces than `ft_un_div`.
   Options not chosen for matching were (a) source word types only, (c) matching on subword
   coverage, and (d) coverage of a generic non-test text such as news-commentary v9.
   *Residual in subword coverage, seen in the dry run and accepted by the author on 5 December
   2026 before any run:* with word types matched within ±2%, `div_narrow` still has 3.2% more
   source and 2.4% more target piece types than `ft_un_rep` (17,864 / 19,426 against 17,310 /
   18,979), and `div_narrow_dd` has 2.9% more source and 2.3% more target piece types than
   `rep_dedup` (17,854 / 19,426 against 17,347 / 18,993); unmatched, the difference is 7.3% / 7.0%
   (`ft_un_div` against `ft_un_rep`). The sets stay as built and matching is not redone on
   pieces. Every statement of C1-beyond-coverage and C1-beyond-both therefore names its coverage
   measure as word-type counts and prints this residual beside it; neither contrast is described
   as holding subword coverage fixed.
2. **The narrowing rule for `div_narrow`.** Chosen: rule c2 (`phase0/next/e06_build_spec.md`
   §6.5), ordering candidates by a blend (weight λ) of the log pretraining ranks of the row's
   rarest source word and rarest French word on the grid K = 200 (q in steps of 0.005) × λ ∈
   {0, 0.05, …, 1}, with ties broken to the larger q, then the smaller λ; `train.clean.fr` (pinned
   `b0a6ba91…`) is a set-defining input. Measured under Decision 1(b) (dry run, 2026-12-05): c2
   reaches −0.3% / +0.3% (25,068 / 32,773; q = 0.725, λ = 0.55) for `div_narrow` and
   −0.2% / +0.3% (q = 0.805, λ = 0.6) for `div_narrow_dd`, while every bucket of 36 or more tokens
   at `ft_un_rep`'s histogram takes all 30,197 forced rows (shared with `ft_un_div`), so narrowing
   acts only on shorter rows. Options not chosen were (a) caps plus nearest-neighbour matching on
   `log(1 + maxrank)`, (b) caps plus a random draw at the histogram, and (c) one-parameter
   source-only rarest-word ordering.
3. **`A_narrow`'s caps.** Chosen: keep 42,000 / 58,000 as built, set before any run and
   reproducing `A_narrow_42_58.npy`. Measured in the feasibility run (`od3_cap_report`, with
   Decision 6 = keep): 42,000 / 58,000 rebuilds `A_narrow_42_58.npy` (same sha256) at −0.9% /
   +1.6% from `ft_un_div`. The option not chosen was re-tuning the caps to a stricter tolerance on
   a 38,000-46,000 × 54,000-62,000 grid.
4. **What counts as a duplicate for `rep_dedup`.** Chosen: option (a), the exact raw source string
   (E0.5's duplicate measure), without recomputing `rep`; the rates under option (b) (normalised
   source: lowercased `\w+` sequence with digits masked, after Lo et al. 2018) are reported
   descriptively only. Measured (dry run, 2026-12-05): (a) removes 19,845
   repetitive rows and 252 diverse rows (all of 3-7 tokens), leaving 198,333 rows per side
   (`rep_dedup`: 25,256 source types, 32,562 French types at B = 6,000,000, mean `rep` 0.378,
   6,131,873 French tokens); descriptively (scratch rebuild and feasibility run), (b) removes
   27,401 repetitive and 1,017 diverse rows (356 with 8 or more tokens), leaving 191,718 rows per
   side and 5,962,403 French tokens. Options
   not chosen were registering (b) as the arm, recomputing `rep` after deduplication, or
   near-duplicate removal (placed in W4, WMT 2027).
5. **A set that holds coverage and duplicates fixed together.** Chosen: option (b) — build the
   ninth set `div_narrow_dd` (nine sets, 45 runs, derived: 9 × 5) and register `C1-beyond-both`,
   counted among the primary contrasts of Decision 9. Measured under rule c2 with Decision 1(b)
   (dry run, 2026-12-05): matched to `rep_dedup`'s 198,333-row histogram and rebuilt coverage
   (25,256 source types and 32,562 French types at B = 6,000,000; dry run, 2026-12-05),
   `div_narrow_dd` reaches −0.2% / +0.3% (q = 0.805, λ = 0.6), adding
   5 runs and 2 waves (derived: 12 − 10). Options not chosen were (a) keeping eight sets and
   stating the gap, or (c) replacing `div_narrow` with `div_narrow_dd`.
6. **Top-band rows inside the random draws.** Chosen: keep top-band rows (QE ≥ 0.8959) in the
   random draws (E0.5's rule) and report the counts. Measured: top-band rows are 9.1% of `R0` and
   11.7% of `A_narrow`, and exact overlaps with `ft_topk` and each anchor are recorded in the
   manifest. The option not chosen was removing top-band rows from every random arm.
7. **The pretraining-exposure difference.** Chosen: accept and report the pretraining-exposure
   difference rather than matching on it. Measured on the source measure (dry run, 2026-12-05):
   38.3% for `A_narrow` and 38.2% for `R0` against 36.8% for `ft_un_div`. The option not chosen was
   adding pretraining exposure to `A_narrow`'s matching.
8. **Step count for the 198,333-row sets.** Chosen: keep 10,000 steps for the 198,333-row sets
   too, keeping the same recipe across all sets with no claim drawn across histograms. At 10,000
   steps the 198,333-row sets make about 9.7 passes (derived: 192 × 10,000 / 198,333), against 9.0
   passes for the 214,489-row sets. The option not chosen was matching pass counts at about
   9,250-9,300 steps.
9. **Multiplicity.** Chosen: no correction in the deciding rule (as in E0.5), stating the
   per-contrast false-alarm rate and reporting all six primary contrasts together; in addition,
   `phase0/e06_report.py` prints a Holm column beside each primary contrast giving its
   Holm-adjusted Welch p-value over the six primary contrasts (N, S, C1-beyond-coverage,
   C1-beyond-duplicates, C1-beyond-both, V), which is reported and decides nothing. Measured:
   E0.5's simulation put the uncorrected rule's false-alarm rate at 3.4-4.5% per contrast. The
   option not chosen was applying Holm correction inside the deciding rule.
10. **Where the run of record is built.** Unchanged (a check, not a choice): fixed by the common
    rules to the training box with Python pinned to E0.5's 3.12.15, gated by reproducing
    `ft_un_div` and `ft_un_rep` byte for byte.
11. **Secondary metrics and test sets.** Chosen: BLEU on newstest2014 stays the deciding measure,
    while chrF, chrF++ (chrF with word order 2), MetricX-24, COMET-22 (flagged: same family as the
    selector) and ForgetGenUse on newstest2014, plus FLORES+ devtest (sentence-level, 1,012
    sentences) as the second out-of-domain en-fr test set and `heldout_un` for all nine sets, are
    all reported and decide nothing. The evaluation writes every system's decoded outputs with
    their sha256 (chrF, chrF++ and ForgetGenUse need no GPU, whereas MetricX-24 and COMET-22 do);
    FLORES+ is gated, so the author handles its access terms and no script handles credentials.
    Options not chosen were omitting secondary metrics or a second test set, using paragraph-level
    WMT24++, or making any `heldout_un` contrast decide. Pinned FLORES+
    (`openlanguagedata/flores_plus`): release 5.1 (CHANGELOG, 2026-11-22), repository commit
    `286d1e920e5ad8cf3a5bbbb5baac111d13d082de` (dev 997 rows, devtest 1,012 rows per language;
    sha256):
    - `dev/eng_Latn.jsonl`: `5b0267273e0ccc7c2c935f9cb19070f26e4c04775180220ea1a33f72bacbe037`
    - `dev/fra_Latn.jsonl`: `bdf545cd63702dcd42800e29e5ea615117ef6c50e0ff6632a9938cfaf8ad88b5`
    - `dev/deu_Latn.jsonl`: `97d8ef6707f18a9ea17210ad001fde21721e9f6a3b5647ccc791266fbbd0201c`
    - `devtest/eng_Latn.jsonl`: `afa116a2ffb7de95aa320c11c229301d76a8108cba3125744c10304ffaa128bd`
    - `devtest/fra_Latn.jsonl`: `86135d21020b70cde4fd0f71d137903e87bc18a219ab38d2f540573abe9b1862`
    - `devtest/deu_Latn.jsonl`: `d221bb2bd72b2ec433fd6b93d25045acbef3038eb0b61b7f6315ba1bb3585d6a`
    The decoder reads one sentence per line. `phase0/e06_flores_text.py` checks the two devtest
    files against the sha256 above, takes each row's `text` field in file order (ids 0 to 1,011,
    equal in the two languages, no line break inside a text) and writes `devtest.en` (sha256
    `612e9fbe87997617c0fa8fa8929654a4f49b728d96738112c2b86ef6a1d78d88`) and `devtest.fr` (sha256
    `7705fd9e7384d9d08bca868845c092d94b11b9fbead4531809df9e669670d7a5`), 1,012 lines each
    (made 2026-12-06); `phase0/e06_decode.py` decodes only files with these sha256.
    The metrics, fixed now (none decides anything; all are computed for every system and the
    re-evaluated baseline on each of newstest2014, `heldout_un` and FLORES+ devtest):
    - chrF and chrF++: sacreBLEU's `CHRF` with character order 6, beta 2, and word order 0
      (chrF) or 2 (chrF++); the sacreBLEU signatures are printed with the scores
      (`phase0/e06_secondary.py`);
    - COMET-22: `Unbabel/wmt22-comet-da`, reference-based, higher is better (flagged: same
      family as the selector), system score as the library returns it
      (`phase0/e06_neural_metrics.py`);
    - MetricX-24: `google/metricx-24-hybrid-large-v2p6` with tokenizer `google/mt5-xl`,
      reference-based (source, hypothesis and reference given; not the QE mode), maximum input
      length 1,536, lower is better, system score = the mean of the segment predictions
      (`phase0/e06_neural_metrics.py`);
    - ForgetGenUse: Saunders & DeNeefe (2024), Eq 1, as implemented in
      `phase0/next/cpu_items/item6_forgetting/forgetgenuse.py`: lost correct uses over reference
      token occurrences (sum L / sum r), for All, ID and OOD reference token types, where tokens
      are lowercased `\w+` words, ID types are those occurring at least once in the target side
      of the system's own fine-tuning set, and the base hypothesis is the baseline re-evaluated
      on the same box. The script's two other aggregations (per base-correct use; macro over
      types) are printed beside it as variants and are not the registered measure.
12. **One draw per set, or a redraw per seed.** Chosen: one draw per set, as in E0.5 (reproducing
    `R0.npy` and `A_narrow_42_58.npy` row for row at seed 42; anchors stay E0.5's files), so
    data-sampling variance stays out of the seed sds and noise floors remain comparable with
    E0.5's (0.11-0.14 BLEU). The option not chosen was redrawing `R0` and `A_narrow` per seed.
13. **An NRC re-ranking arm.** Chosen: no NRC re-ranking arm in E0.6 (E0.6 makes no remedy claim,
    and NRC arms remain in W4, WMT 2027); descriptive bigram-coverage filter shares are computed
    before the tag under N2 without building an arm. The option not chosen was adding a
    Bernier-Colborne & Lo (2019) 20%-discount re-ranking arm in E0.6.
14. **`R0` as the paper's Q2 reference.** Chosen: report both `R0` and `ft_un_random`, with `P` as
    the registered precondition and E0.5's Q2 (0.58 BLEU) standing as registered. The option not
    chosen was replacing `ft_un_random` with `R0` as the sole Q2 reference.
15. **What "narrowness" means for N.** Chosen: type count, as built, with `A_narrow`'s news
    coverage reported. Measured on news-commentary v9 tokens seen at least 5 times: `A_narrow`
    covers 95.29%, between `ft_un_div`'s 94.98% and `R0`'s 96.00%. The option not chosen was
    adding a 5-run arm matched on news-domain vocabulary coverage.
16. **When the piece-level and newstest2014 checks run, and what each may change.** Chosen: both
    checks run on the Mac before the tag with the release's SentencePiece model (`d1c10ea80fb95984…`)
    and the pinned newstest2014 (`data_enfr_v1/test.{en,fr}`, sha256 `967dca93…` / `82526d36…`,
    equal to E0.5's BLEU cache), with the newstest2014 check descriptive only (it cannot change
    any set, cap, tolerance or rule). Both checks were run on 2026-12-05 from the dry run's files
    (`measure_20261205/measure_report.json`): piece types for all nine sets are in the subword
    coverage table under *Descriptive covariates computed before the tag*, and the piece-level
    applied-token imbalances of all contrast pairs and the descriptive newstest2014 coverage check
    are tabulated under the pre-tag checks paragraph above. Options not chosen were deferring either
    check past the tag or allowing newstest2014 to tune a set.
17. **E0.6-LR.** Chosen: yes, and wider than the draft — E0.6-LR runs E0.5's UN triple
    (`ft_un_div`, `ft_un_rep`, `ft_un_random`) at both `lr_scale` 0.15 and 0.4, 5 seeds each (30
    runs, derived: 3 × 2 × 5; about 12 GPU-hours, derived: 30 × 0.39 = 11.7), registered in its
    own section (`tree/prereg_e06_lr.md`) with its own tag and run in the same rental; it is not
    part of E0.6's contrasts and changes none of E0.6's readings. Options not chosen were omitting
    E0.6-LR or running `lr_scale` 0.15 alone (15 runs).
18. **Register V = BLEU(`ft_un_div`) − BLEU(`div_narrow`).** Chosen: register V with E0.5's rule
    (outcomes stated under *Outcomes, stated before the runs* above), counting among the six
    primary contrasts of Decision 9 and costing no extra runs. Measured under rule c2 with
    Decision 1(b) (dry run, 2026-12-05): `ft_un_div` and `div_narrow` share 126,893 of their 214,489
    rows, including all 30,197 rows of 36 or more tokens, so V compares them only on their shorter
    rows. The option not chosen was leaving V unregistered.

---

## E0.6-LR — does the within-UN gap exist at lower learning rates? (decisions taken 2026-12-05; one review 2026-12-06; registered by its own tag `e06lr-prereg-v1` before the first run)

All repetitiveness results so far (E0.4, E0.5, and the lr-1.0 follow-up to E0.3) were obtained at
`lr_scale` 1.0. At E0.3's rule-selected `lr_scale` 0.15, the whole top band was not detectably
worse than matched random text (0.26 BLEU, not significant). At `lr_scale` 1.0, E0.5 showed inside
UN text, at matched size and length histogram, that the repetitive half costs 2.63 BLEU more on
newstest2014 than the diverse half (Q1, t = 33.3), and that the diverse half is 0.58 BLEU worse
than matched random UN text (Q2, t = −7.0). E0.6-LR asks whether that within-UN gap exists at
lower learning rates (`lr_scale` 0.15 and 0.4).

E0.6-LR is registered as its own section with its own tag and runs in the same rental as E0.6. It
is not part of E0.6's contrasts, and neither experiment changes any of the other's readings: a
bridge that fails in E0.6 gates nothing here.

**Design: three sets, two learning rates, five seeds, one machine.** Every set is UN text only,
reusing E0.5's three UN files unchanged, by the sha256 recorded in E0.5's manifest
(`~/mt_local/phase0_final/e05_results/data/phase0_e05/manifest.json`) and printed in E0.6's
"Inputs are pinned" (`ft_un_div.en` `51d9ec11…`, `ft_un_rep.en` `940cde0f…`, `ft_un_random.en`
`80fa6aea…`; the French sides `1957872a…`, `9373be1f…`, `1b54a882…`). The runs read the files of
E0.6's verified build directory and write nothing into it. No new sets are built.

| set | source file | rows | source word types | French types @6.5M | source repeated-8-gram share | duplicate sources | QE mean | role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ft_un_div` | E0.5's file, unchanged (sha256 pinned) | 214,489 | 33,874 | 43,021 | 0.000 | 0.00% | 0.8990 | diverse UN half |
| `ft_un_rep` | E0.5's file, unchanged (sha256 pinned) | 214,489 | 25,134 | 32,684 | 0.433 | 8.45% | 0.8993 | repetitive UN half |
| `ft_un_random` | E0.5's file, unchanged (sha256 pinned) | 214,489 | 58,441 | 69,320 | 0.087 | 0.23% | 0.8629 | matched random UN text |

All three sets share E0.5's exact source-length histogram.

**Runs.** 3 sets × 2 rates × seeds **42, 1, 2, 3, 4** = 30 runs (derived: 3 × 2 × 5), on one
machine in the same rental as E0.6. The two learning rates are:
- `lr_scale` 0.15 (the rate E0.3's frozen rule selected);
- `lr_scale` 0.4 (about the geometric mean of 0.15 and 1.0, fixed now).

Everything else is exactly as E0.6's runs:
- spike guard off (D9);
- the final checkpoint with `--keep-last 1` (E0.4's recorded deviation from D8, kept for
  comparability);
- the same v1.1 averaged base checkpoint and the same 10,000 steps (9.0 passes over the 214,489-row
  sets, PROTOCOL "E0.5");
- the same evaluation as E0.6: newstest2014 (deciding) and `heldout_un` (reported only),
  beam 5, length penalty 1.0, `--max-src-tokens 254`, plus FLORES+ devtest (reported only; the
  author handles its access terms and no script handles credentials), writing every system's
  decoded outputs with their sha256. The test files are E0.6's: newstest2014 (sha256
  `967dca93…` / `82526d36…`), `heldout_un` (`f70e725e…` / `7daf654f…`) and the FLORES+ devtest
  text files pinned in E0.6's Decision 11 (`612e9fbe…` / `7705fd9e…`). The secondary metrics are
  E0.6's Decision 11, with the same models and settings, for all 30 systems and the baseline.

The baseline re-evaluated on the same box (recorded beside E0.4's and E0.5's 35.31 / 46.83) is
used for the descriptive baseline-change comparison below. Every contrast is within the same rate
and the same rental.

**The contrasts.** Each is a BLEU difference on newstest2014, computed at each rate `r` ∈
{0.15, 0.4} separately and oriented so that a positive value is the registered direction:

| contrast | rate (`lr_scale`) | definition | positive means |
| --- | --- | --- | --- |
| **Q1(0.15)** | 0.15 | BLEU(`ft_un_div`) − BLEU(`ft_un_rep`) | the repetitive half costs more than the diverse half at `lr_scale` 0.15 |
| **Q2(0.15)** | 0.15 | BLEU(`ft_un_random`) − BLEU(`ft_un_div`) | the diverse half costs more than matched random UN text at `lr_scale` 0.15 |
| **Q1(0.4)** | 0.4 | BLEU(`ft_un_div`) − BLEU(`ft_un_rep`) | the repetitive half costs more than the diverse half at `lr_scale` 0.4 |
| **Q2(0.4)** | 0.4 | BLEU(`ft_un_random`) − BLEU(`ft_un_div`) | the diverse half costs more than matched random UN text at `lr_scale` 0.4 |

**The rule, for every contrast.** E0.5's rule, unchanged. A gap counts only if it exceeds the
seed-noise floor (the larger seed sd of the two sets) *and* is Welch-significant at 0.05,
two-sided, using the exact critical value at the fractional Welch-Satterthwaite df
(`phase0/probe_stats.py`, `contrast()`). Five seeds per set. A contrast that does not clear the
rule is reported as **not detected**, with its bound beside it (`bound` = max(noise, crit × se)).
A null is never read as a finding and is never reported as "equal". There is no correction for
multiple contrasts; all four contrasts (Q1(0.15), Q2(0.15), Q1(0.4), Q2(0.4)) are reported
together, whatever they say. No Holm column is printed for E0.6-LR. The outcomes are applied by
`phase0/e06_report.py --lr` to newstest2014. E0.5's simulation put the rule's false-alarm rate at 3.4-4.5% per
contrast.

**Outcomes, stated before the runs.**

*Q1 across the two lower rates (Q1(0.15) and Q1(0.4)):*
The three branches below cover every combination of the two contrasts' outcomes (detected in
the registered direction, not detected, reversed), and exactly one applies:
- **Q1 detected at 0.15** (whatever Q1(0.4) shows): the repetitive half's cost is not confined
  to an aggressive rate. Q1(0.4) is reported beside it by its own outcome: detected, not detected
  with its bound, or reversed by direction alone.
- **Q1 detected at 0.4, and not detected or reversed at 0.15:** the cost is established down to
  `lr_scale` 0.4; at 0.15 it is reported with its bound (if not detected) or by direction alone
  (if reversed); the paper's scope statement says so.
- **Q1 detected at neither rate:** the result stands for `lr_scale` 1.0 only, and the abstract
  says so; a rate that is not detected is reported with its bound, and a rate that is reversed by
  direction alone.

*Q2 at each rate separately (Q2(0.15) and Q2(0.4)):*
- **Detected:** reported with no reading beyond E0.5's.
- **Not detected:** reported with its bound; no reading.
- **Reversed:** reported by direction alone; no reading beyond E0.5's.

*Independence from E0.6:* E0.6-LR is not part of E0.6's contrasts, and neither experiment
changes any of the other's readings.

*Reported and deciding nothing (descriptive only, no test):*
- The three-point curve of Q1 and Q2 against `lr_scale`: 0.15, 0.4, and E0.6's `lr_scale` 1.0
  bridges Q1′ and Q2′ from the same rental (never pooled with E0.5's numbers).
- Each set's BLEU change from the re-evaluated baseline on the same box at each rate (`lr_scale`
  0.15, 0.4, and E0.6's 1.0), so that the gap can be read beside the total forgetting at that rate.
- All three sets on `heldout_un` at each rate, each contrast's gap at the trainer's intermediate
  dev evaluations (logged every 1,000 steps, no extra checkpoint kept), and the secondary metrics
  and FLORES+ devtest outputs produced by E0.6's evaluation pipeline.
- A null is never read as a finding.

**Tokens.** Equal steps means equal sentence pairs, so the arms of each contrast make the same 9.0
passes over the same number of rows. The E0.5 rule applies unchanged. The three files are E0.5's
unchanged sets (in E0.5 the Q1 pair differed by 2.15% in applied tokens and the Q2 pair by 2.42%).
For each contrast at each rate, the report prints the applied-token imbalance from exact counts,
which set got more tokens, and a bound on its worth (the imbalance as a share of the fine-tuning
steps, times the steeper of the two sets' own dev-BLEU slopes over the second half of training); a
bound above the contrast's noise floor qualifies its verdict line.

**Not to be done after seeing results:** additional learning rates, more sets, more seeds, other
step counts, a different statistic or threshold, another deciding test set, or any pooling of
E0.3's, E0.4's, E0.5's or E0.6's numbers into any contrast or test (the three-point curve above
places E0.6's two bridges beside these contrasts and tests nothing).

This is E0.6-LR: a scope check on learning rate, not a gate.

**Cost and what to rent** (training runs; all derived figures marked):
- 30 runs (derived: 3 sets × 2 rates × 5 seeds) on four cards is 8 waves (derived:
  ceil(30 / 4) = 8).
- At E0.5's 0.39 GPU-hours per run, E0.6-LR needs 11.7 GPU-hours (about 12 GPU-hours, derived:
  30 × 0.39), about 2.9 h on a 4x RTX 5090 box (derived: 11.7 / 4). E0.5's 30 runs took 8 waves in
  2 h 54 min (174 min) including the 25-minute cache warm-up (`phase0/README.md`, 21:24-00:18 UTC),
  or about 2.5 h without a second warm-up in the same rental (derived: (174 − 25) / 60 = 2.48 h;
  9.9 GPU-hours on four cards, derived: 2.48 × 4).
- Disk is about 90 GB incremental on the same box as E0.6 (derived: 30 runs × 3 GB, by
  `e05_run.sh`'s estimate).
- At the llm memo's $0.60-0.80 per GPU-hour, E0.6-LR training is about $7-9 (derived:
  11.7 × $0.60 = $7.02 to 11.7 × $0.80 = $9.36; or $7-10 at the rounded 12 GPU-hours, derived:
  12 × $0.60 = $7.20 to 12 × $0.80 = $9.60).
- Same rental with E0.6: combined with E0.6's 45 runs, the training rental is 75 runs (derived:
  45 + 30), 20 sequential waves (derived: 12 + 8), about 28.3-29.3 GPU-hours (derived:
  16.6 + 11.7 = 28.3 to 17.55 + 11.7 = 29.25; about 7.1-7.3 h on four cards, derived:
  28.3 / 4 = 7.08 to 29.25 / 4 = 7.31), about 235 GB disk (derived: 75 × 3 + 10), and about
  $17-23 (derived: 28.3 × $0.60 = $16.98 to 29.25 × $0.80 = $23.40). GPU time for MetricX-24 and
  COMET-22 scoring is additional and not estimated in the figures above.

---

## E0.7 — does the within-source result replicate on en-de? (DRAFT 2026-10-16, not registered)

E0.5's within-source result rests on one pair (en-fr), one source (UN), one pool and one base model.
Prior-art risk 3 in `PRIOR_ART_E04.md` ("it is the pool, not the metric") needs a second pool or
pair. The fixed en-de corpus is scored (`ende_scored.tsv`, 4,238,227 rows, the same pinned
CometKiwi-22 revision, on a different software stack than en-fr) and labelled (ende memo). Copying
en-fr's band share does not give usable set sizes, so E0.7 is a scaled-down replication **inside
Europarl**.

This is a weaker test of C1 than en-fr, in four ways stated before any run:
- The repetitive half is about half as repetitive: Europarl rep_mean 0.197 against UN 0.433, and
  duplicate sources 1.03% against 8.45%.
- The vocabulary gaps are smaller: the repetitive half has 81% of the diverse half's types, against
  74% in en-fr.
- The base has seen every fine-tuning row (under OPEN DECISION 3(a)).
- The band is the top 23.6% of the pool, not about 6%.

It is stronger in four ways:
- Every row has an exact source label.
- Pretraining exposure is balanced in every triple (under the recommended base).
- Random length-matching never runs short.
- Before matching, the repetitive half is *longer* than the diverse half (Europarl at the 1M band:
  29.2 against 21.5 tokens, *derived* from the ende memo's rows.npz and band indices; all sources:
  26.6 against 20.4), the reverse of en-fr over all sources (19.0 against 28.6). Once 29.2 against
  21.5 is re-derived by the build, a gap here cannot come from short, formulaic text.

**Design: a held-out set, a retrained base, three Europarl sets, five seeds, one machine.**

*Source labels* (port of `ende/s1_labels.py` to `phase0/e07_source_labels.py`):
- Every corpus row is hashed after the corpus's own processing (`strip()`, then internal CR replaced
  by a space, as in `rebuild_corpus.py --mode fixed`), and matched against statmt de-en europarl-v7,
  commoncrawl and news-commentary-v9.
- Result: **all 4,238,227 rows matched**. Europarl 1,864,681 (44.0%), CommonCrawl 2,175,206
  (51.3%), News Commentary 198,340 (4.7%).
- 318 rows occur in more than one source and go to the first-listed source, Europarl.
- `ende_scored.tsv` matches the corpus row by row, except two rows (0-based 1,246,484 and
  1,246,485) where a tab in the German became a space.

*Held-out set, reserved first.* `heldout_europarl`, 2,000 rows, drawn before anything else, with
E0.3's mechanism (`e03_build_controls.py`):
- draw `RandomState(42).choice` over the eligible Europarl-labelled rows, as
  `e03_build_controls.py` does (not over deduplicated unique pairs);
- reserve, and remove from **both the base's training corpus and the fine-tuning pool**, every row
  sharing the exact pair, the normalised source or the normalised target of a held-out row (NFKC,
  casefold, whitespace collapsed).

Applying this reservation shifts the set sizes below by less than 0.1% (ende memo; the counts below
were made without it). Whether a second held-out set is wanted is OPEN DECISION 8; the memo's
details mention "2 x 2,000 rows", **to check**.

*Base, retrained.* The en-de base has to be retrained in any case: the earlier en-de cells were
trained on the misaligned corpus. Recommended (OPEN DECISION 3): the earlier en-de Base recipe on
the full fixed corpus minus the held-out rows. Every fine-tuning row is then 100% seen in
pretraining, exactly balanced across arms. The base config, step count and dev set are **to check**
against the earlier en-de Base cells and are fixed in the registered text. The base is the one
averaged checkpoint every fine-tuning run starts from. Its newstest2014 en→de and
`heldout_europarl` BLEU are recorded before any fine-tuning run, and a base below a threshold fixed
in the registered text (to set from the earlier en-de Base cells, **to check**) stops the
experiment.

*The band.* The top 1,000,000 rows by CometKiwi score (stable sort), then exact-pair dedup keeping
the first copy. This is E0.3's registered n_ft, the same absolute rule as en-fr.
- The top 1,000,000 rows (23.6% of the pool), 994,881 after exact-pair dedup (23.5%, *derived*:
  994,881 / 4,238,227; the ende memo's share_of_pool 0.2359 counts the 1,000,000 selected rows).
- QE 0.8599-0.9146, mean 0.8689 (en-fr band: 0.896-0.914).
- Composition: Europarl 71.0%, CommonCrawl 20.4%, News Commentary 8.7%.

*`ft_random`.* `RandomState(42).choice` over the unique pool, of size k = the band's unique size, as
in `e03_build_controls.py`. The order of the held-out draw and the `ft_random` draw on the RNG
stream mirrors that script (**to check**).

*`rep`.* E0.4's statistic over the whole band (lowercased `\w+`, blake2b-64 8-gram keys, count above
one over the band, rows under 8 tokens take 0). The median is 0.0, so the split is `rep > 0`
against `rep = 0`. 13.5% of band rows have `rep > 0` (en-fr 927k band: 27.0%).

**Sets.**

| set | built from | rows | role |
| --- | --- | --- | --- |
| `ende_ep_div` | Europarl rows of the band with `rep = 0` | 104,521 | diverse half |
| `ende_ep_rep` | Europarl rows of the band with `rep > 0` | 104,521 | repetitive half |
| `ende_ep_random` | Europarl rows of `ft_random`, the halves' exact length histogram | 104,521 | matched random |
| `ende_all_div`, `ende_all_rep`, `ende_all_random` (secondary, OPEN DECISION 5) | the same over all sources | 134,479 each | replication of E0.4's all-source contrast |

- The halves are paired by E0.4's stratified length matching (seed 42). The Europarl halves are
  built in the band's own order on both sides: score order with the first copy kept, as
  `e03_build_controls.py` writes `ft_topk` and as `ende/s2_bands.py` iterates it. Length buckets of
  the random arm fill in `ft_random`'s draw order, as in `e05_build.py`. The secondary all-source halves use `e04_split.py`'s order,
  which sorts the repetitive side by `rep`, as E0.4 did and as the memo measured them.
- The random arm is an exact-histogram draw, seed 42, **exact match or nothing**. The tightest
  bucket holds 2.78x what is needed (11.7x from the whole Europarl pool). Band rows are not removed
  from it: 38,673 of its 104,521 rows (37%) are band rows (*derived* from the ende memo's saved
  indices; the memo's 38,649 is its draw from the whole Europarl pool).
- The run of record is built on the training box. The ende memo ran under Python 3.14.3 / Unicode
  16.0, against en-fr's 3.12.15 / Unicode 15.0. The manifest records the sha256 of every output,
  as E0.5's did.

**Inputs are pinned.** The build refuses inputs whose sha256 differs from:
- the fixed en-de corpus `train.clean.{en,de}`: `b976980a…` / `b662c96b…` (the values
  `ende_scored.tsv`'s meta records, `phase0/README.md`);
- `ende_scored.tsv` itself (sha256 to record);
- the statmt de-en files used for the labels: europarl-v7, commoncrawl and news-commentary-v9,
  `.en` and `.de` each (sha256 to record).

Every fine-tuning run likewise refuses a base checkpoint or config other than the retrained one
(sha256 recorded when it is trained).

**Runs.** 3 sets x seeds **42, 1, 2, 3, 4** = 15 runs, or 30 with the secondary triple, on one
machine in one session. Every run uses:
- lr_scale 1.0, spike guard off, final checkpoint with `--keep-last 1`;
- the retrained en-de base;
- the step count of OPEN DECISION 2;
- evaluation on newstest2014 en→de (deciding) and `heldout_europarl` (in-domain, secondary), with
  the secondary metrics of OPEN DECISION 13.

The decoding settings follow the earlier en-de cells (**to check**). The pass counts below assume
the en-de config caps batches at 192 sentences, as en-fr's does (**to check**, OPEN DECISION 6).

**Steps against passes** (about 192 pairs per step, implied by en-fr):

| rows per set | passes at 10,000 steps | steps for 9.0 passes |
| --- | --- | --- |
| 104,521 (Europarl) | 18.4 | 4,896 (memo); 4,899 at exactly 192 pairs per step; 4,873 to match en-fr's exact 8.95 (*derived*) |
| 134,479 (all sources) | 14.3 | 6,300 |

**Measured on the sets before any run** (ende memo, Mac, without the held-out reservation). At
identical word counts (3,044,342 words, 1M band, Europarl):

| set | source word types | duplicate sources | rep_mean | rows with rep > 0 | QE mean | pretraining exposure (recommended base) |
| --- | --- | --- | --- | --- | --- | --- |
| `ende_ep_div` | 27,898 | 0 | 0 | 0 | 0.8686 | 100% |
| `ende_ep_rep` | 22,538 | 1.03% | 0.197 | all | 0.8692 | 100% |
| `ende_ep_random` | 32,860 | 0.008% | — | 12.8% | 0.8388 | 100% |
| en-fr UN, for reference (div / rep / random) | 33,874 / 25,134 / 58,441 | 0 / 8.45% / 0.23% | rep 0.433 | random 25.5% | — | 36.7 / 36.7 / 37.9% (pairs) |

What else was measured:
- **The matched Europarl sets are longer** than en-fr's: mean 29.1 tokens, against 26.1 for en-fr
  UN.
- **The source confound exists in en-de too, which is why only the single-source triple decides.**
  After matching at the 1M band, the diverse all-source half is 74.1% Europarl, 16.2% CommonCrawl
  and 9.7% News Commentary, and the repetitive half 77.7%, 20.7% and 1.5%. News Commentary is
  news-like and favours the diverse half on newstest2014.
- **The band over-selects repetition relative to random text, not relative to the bottom band.**
  - Against length-matched random text, the band has 13.5% of rows with `rep > 0` against 8.0%
    (1.7x), or 14.7% against 10.8% (1.4x) inside Europarl.
  - At the 6% band, the bottom-QE band of the same size has about the same `rep > 0` share as the
    top band (9.05% against 9.28%),
    but far more repetition per row (rep_mean 0.067 against 0.0245) and more duplicate sources
    (2.25% against 0.46%).
- **In Europarl, "repetitive" means shared parliamentary phrases** ("Member State of the European
  Union"). In CommonCrawl it means hotel and booking templates.
- **The leave-out base was costed (OPEN DECISION 3).** It removes 517,567 rows (12.2%) from
  pretraining, leaving 3,720,660 and removing 24.3% of Europarl. It would still leave 8-gram
  exposure of 0.6% (diverse), 9.7% (repetitive) and 2.8% (random). That asymmetry is built into
  the statistic; en-fr had it too, unmeasured.

**The rule, for every contrast.** E0.5's rule, unchanged (noise floor *and* exact Welch at 0.05,
`probe_stats.py`). Five seeds per set. A contrast that does not clear the rule is **not detected**,
with its bound. The outcomes are applied by `phase0/e07_report.py` to newstest2014 en→de.

**Outcomes, stated before the runs.**

*Q1-de: `ende_ep_rep` against `ende_ep_div`.*
- **YES, the repetitive half is worse.** C1's within-source result replicates on a second pair, a
  second source and at full pretraining exposure, with the halves' natural length difference
  running the other way. "It is the pool" is answered for one further pool and pair. It is still
  one QE model, and the en-de band is the top 23.6% rather than about 6%.
- **NOT DETECTED.** This is reported as a failed replication at a weaker dose, with its bound. It is
  not explained away, but it does not cleanly contradict en-fr, for the reasons stated before the
  runs: the treatment is about half as strong, and every row was seen in pretraining. The paper's
  C1 is then scoped to en-fr UN text.
- **REVERSED, the diverse half is worse.** C1 does not generalise. This is reported, and the paper's
  C1 is scoped to en-fr UN text.

*Q2-de: `ende_ep_div` against `ende_ep_random`.*
- **A, not detected.**
- **B, the diverse half is worse**, as in en-fr.
- **C, the diverse half is better.**

Every reading of Q2-de carries two facts. The random arm is 37% band rows (the like-for-like
en-fr arm, `ft_un_random`, has 8.8% of its rows as exact pairs of `ft_topk`: 18,947 of 214,489, a
scratch count on E0.5's files, re-derived in the build; E0.5's 2-3% is overlap with each half,
not with the band), so the contrast is diluted towards "not detected". The random arm's QE is
lower (0.8388 against 0.8686).
If Q1-de is NOT DETECTED or REVERSED, Q2-de is reported by its letter alone.

*Reported and deciding nothing:*
- all sets on `heldout_europarl`;
- the secondary metrics of OPEN DECISION 13;
- each contrast's gap at the trainer's intermediate dev evaluations, as in E0.6 (the deciding
  checkpoint stays the final one);
- the all-source triple, if run, with the same two contrasts. Its source mix differs (News
  Commentary 9.7% against 1.5%) and favours the diverse half on news, so it is a replication of
  E0.4's form, not a test;
- the size of any en-de gap against any en-fr gap. **No claim is drawn from it**: they differ in
  pair, source, rows, passes, exposure and dose.

**Tokens.** As in E0.5: for each deciding pair, the exact applied-token imbalance, which set got
more, and the bound on its worth, which qualifies the verdict if it is above the noise floor. In
en-de the repetitive half is longer before matching, so the direction of the imbalance is not known
in advance.

**Not to be done after seeing results:** another band, another step count, more seeds, another
random-arm rule, another base, another statistic or threshold, a second held-out set added
afterwards, or any pooling with en-fr numbers.

This is E0.7: an explanatory replication, not a gate.

**Cost and what to rent:**
- the en-de base retraining, whose cost is **to check** against the earlier en-de Base run;
- 15 fine-tuning runs (4 waves on four cards), or 30 with the secondary triple (8 waves, about the
  size of E0.5's session).

The base must be trained after the held-out reservation and, under the leave-out option, after the
sets are built. So the build comes first in either case.

### OPEN DECISIONS (E0.7)

1. **Band.** The 1M band (E0.3's absolute n_ft; Europarl sets of 104,521 rows), or the 6% share
   (sets of 18,217 rows, about 105 passes at 10,000 steps). The 6% share and an absolute 250k band
   are nearly the same set (252,756 against 248,198 unique rows), so that is not a real choice.
   Also open: whether the paper accepts a top-24% band as "the QE top band" for en-de.
   **Recommendation: the 1M band.** State its share of the pool beside it, and keep the 6% band as
   the descriptive anchor for over-selection (9.28% against 4.26% of rows with `rep > 0`).
2. **Step count.**
   - (a) 10,000 steps: the same recipe as every en-fr fine-tuning run, about 18.4 passes;
   - (b) about 4,900 steps (4,873-4,899 *derived*, 4,896 in the memo): the same passes as en-fr, 9.0.

   The trade-off, stated once: steps and passes cannot both match en-fr. (a) keeps the number of
   updates and the recipe and doubles the passes; (b) keeps en-fr's passes over each row (about 9)
   and changes the recipe, at about half the training time. Whichever is held fixed, the other is a
   reviewer's target. **Recommendation: (a) 10,000 steps.** It keeps one fine-tuning recipe across
   E0.4-E0.7; passes already differed between E0.5's triples (7.9 against 9.0), and the protocol
   draws no claim across sets with different passes. Against it: Waldendorf et al. (App. G.2)
   report filtering effects shrinking with more updates, so a null at 18.4 passes is harder to read
   against en-fr's 9. Register the pass count beside every result. If the author prefers (b), the
   exact step count must be fixed only after OPEN DECISION 6 is confirmed.
3. **Base.**
   - (a) the full fixed corpus minus the held-out rows: 100% exposure, balanced in every triple;
   - (b) leave-out: the corpus minus the fine-tuning arms (3,720,660 rows, 24.3% of Europarl
     removed): near-0% exposure, with the residual 8-gram asymmetry above.

   This must be decided before the base is trained. Under (a), a failed replication cannot be told
   apart from the exposure regime, though a successful one extends the claim across exposure
   levels. **Recommendation: (a)**, as the memo's recommended design. Write in the registered text
   that fine-tuning then reweights data the model has already seen.
4. **The random Europarl arm.** Keep en-fr's rule (random from `ft_random`, band rows included, 37%
   overlap), or exclude band rows: drawn from `ft_random`'s Europarl rows outside the band
   (269,361 rows), the tightest bucket holds 1.81x what is needed (*derived* from the ende memo's
   `rows.npz`, its band and an emulation of the `ft_random` draw), or 7.75x if drawn from the whole
   Europarl pool outside the band (the memo's `random_from_pool_same_source_excluding_band`), which
   also drops the `ft_random` parent. Either exclusion departs from en-fr's rule.
   **Recommendation: en-fr's rule**, for comparability, with the dilution stated in the Q2-de
   readings.
5. **The all-source secondary triple** (134,479 rows each, 15 more runs). Run it, or skip it.
   The trade-off, stated once: about 6 more GPU-hours (*derived*: 15 x E0.5's 0.39 GPU-hours per
   run) buy a replication of E0.4's form on a second pair, which can never decide anything because
   its source mix favours the diverse half on news (News Commentary 9.7% against 1.5%).
   **Recommendation: run it, secondary only, in the same session**, since a later run could not join
   the same batch; the plan's cut rule drops it first if time runs short.
6. **Sentence cap.** Confirm that the en-de fine-tuning config caps batches at 192 sentences like
   en-fr's. This is a check, not a choice: the pass counts depend on it.
7. **A CommonCrawl single-source arm** (27,886 rows per half; repetitive rep_mean 0.518, 5.4%
   duplicate sources) as a high-repetition comparison. **Recommendation: not in E0.7.** At 10,000
   steps it is about 69 passes (*derived*), a different regime.
8. **Held-out sets.** Only `heldout_europarl`, or also a second set (the memo's "2 x 2,000",
   **to check** what the second was meant to be). Also the eligibility rule: E0.3's mechanism over
   all eligible Europarl-labelled rows, or, as a stated departure from it, unique pairs only, or
   only pairs whose source and target occur once in the corpus.
   **Recommendation: one set, E0.3's mechanism**, for comparability with en-fr's heldout_un.
9. **Base recipe and stopping rule.** The earlier en-de Base config on the fixed corpus, with its
   stopping rule (steps or tokens), step count, dev set, which checkpoint or average becomes the
   base, and its SentencePiece model, all fixed before training (**to check** the values; the
   original Base en-de cells' best checkpoints lie at 168,000-300,000 steps, `phase0/README.md`).
   No source fixes
   them, and without them the en-de base cannot be called comparable to the en-fr v1.1 base (step
   105,000, averaged); README E0.2 and PROTOCOL.md §1-7 show how contested "convergence" is here.
   **Recommendation: as the earlier cells**, recorded in the registered text with the config's
   sha256, and answered before the base is trained (with OPEN DECISION 3).
10. **Further out-of-domain test sets**, reported only. Candidates are the WMT18 de-en multi-domain
    sets (Koehn et al. 2018), which would need reversing for en→de, and FLORES-200 (Waldendorf et
    al.). Availability is **to check**. **Recommendation: newstest2014 decides; add at most one
    reported set if it needs no further decisions.**
11. **Descriptive checks on the statistic.** Report the share of band rows under 8 tokens (they take
    `rep = 0` automatically; 5.8% of rows in both the 6% band and the 1M band, 5.6% of the 1M
    band's Europarl rows, ende memo's `s3_report.json`). Report a number-masked `rep`
    variant (after Lo et al. 2018). **Recommendation: both, descriptive only.**
12. **Scoring direction.** Confirm that the en-de QE scores were computed in the fine-tuning
    direction (en→de). Peter et al. note scoring one direction and reusing it as a bias. This is
    **to check**, not a choice.
13. **Secondary metrics**, as E0.6's OPEN DECISION 11: chrF and MetricX-24 reported, not deciding,
    and COMET-22 reported with a flag because it shares a family with the CometKiwi-22 that
    selected the band. **Recommendation: all three, reported only.** BLEU on newstest2014 en→de
    stays the deciding measure.

---

## E1.0 — does the repetitiveness gap hold when an LLM is fine-tuned? (DRAFT 2026-10-16, not registered)

E0.4-E0.6 fine-tune one released, pretrained 60M-parameter Transformer-base (v1.1, step 105,000,
averaged). Waldendorf et al. 2025
say in their Limitations that they did not fine-tune larger multilingual models, and Saunders &
DeNeefe leave LLMs to future work. Two papers point the other way on Q2 for LLMs. Pombal et al.
found CometKiwi top-k beating random for Gemma-2-2B (en→zh COMET 79.28 against 76.78). Fujita de
Mello & Takada 2025 (arXiv 2512.11388) report CometKiwi top-10k beating random with LoRA in BLEU in
8 of 8 cells and in COMET in 6 of 8, from single seeds. Their tables contain apparent copy errors
(**to check** against the PDF). E1.0 asks whether E0.5's within-UN contrasts hold when a base LLM
is fine-tuned on the same files. It replaces the previous `WMT2027_PLAN.md`'s E3.1, which planned R/2xN/2xQ/1xD/C
x 3 seeds at about 100 GPU-hours. A second model (a second family only if OPEN DECISION 1 picks
Gemma-3-4b-pt) is a bridge, not a general LLM claim.

**Design: a pilot gate, then four stages, 30 training runs.** The model is **Qwen/Qwen3-1.7B-Base**
(Apache-2.0, not gated; 1.7B total / 1.4B non-embedding parameters; 28 layers). It is a base model,
not an instruct one, and is not translation-tuned. The data are E0.5's three UN files, unchanged
(sha256 from E0.5's manifest; uploaded from
`/Users/Euswbnic/mt_local/phase0_final/e05_results/data/phase0_e05/`). No set is subsampled:
subsampling would thin out the repeated 8-grams and the 8.45% duplicates, which are the treatment.

**Revisions are pinned.** Every model, metric and dataset (Qwen/Qwen3-1.7B-Base, the second
model, google/metricx-24-hybrid-xl-v2p6, wmt22-comet-da, google/wmt24pp, and
openlanguagedata/flores_plus, v4.6 per the llm memo) is pinned by Hugging Face commit, recorded in
the registered text, and the run refuses a different revision, as D7 does for CometKiwi
(`1ad78519…`) and infoxlm-large (`d616d637…`). The commits are **to record**.

| stage | what | sets | seeds | runs |
| --- | --- | --- | --- | --- |
| 0, pilot gate | 8-shot base model, no fine-tuning | — | — | 0 |
| 1, learning rate | LoRA at 1e-4, 2e-4, 4e-4; chosen on FLORES+ dev only, then frozen | `ft_un_random` | 42 | 3 |
| 2, core | LoRA at the frozen rate | `ft_un_rep`, `ft_un_div`, `ft_un_random` (214,489 each) | 42, 1, 2, 3, 4 | 15 |
| 3, full fine-tuning | full fine-tuning, lr 2e-5, 8-bit AdamW, no sweep | `ft_un_rep`, `ft_un_div` | 42, 1, 2 | 6 |
| 4, second model (a second family only under OPEN DECISION 1(a)) | LoRA at the Qwen rate, no sweep (OPEN DECISION 1) | `ft_un_rep`, `ft_un_div` | 42, 1, 2 | 6 |
| by amendment, before E1.0's first run | the vocabulary-matched set(s) from E0.6, by an amendment registered after E0.6 reports, so these runs join stage 2's session | E0.6's files, unchanged | 42, 1, 2, 3, 4 | 5 (or 10) |

*Stage 0, the pilot gate.* It runs before any training run counts:
- **P1.** The base model, 8-shot on FLORES+ en→fr with exemplars from FLORES+ dev, must reproduce
  Shang et al. (arXiv 2602.11961v3, Table 5): 39.7 spBLEU / 83.8 COMET, within the tolerance of
  OPEN DECISION 2. **Checked by the author, 2026-11-27** (arXiv v3; notes in
  `eamt2027/reading_notes/10_shang_2026.md`): the number is on FLORES+ devtest (1,012 sentences),
  with eight exemplars drawn at random from FLORES+ dev and reused for every test sentence, in the
  prompt format `X=Y`; spBLEU is sacreBLEU with the `flores200` tokenizer; COMET is
  `Unbabel/wmt22-comet-da`, reported on a 0-100 scale. Not reported: whether "Qwen3-1.7B" is the
  Base or the post-trained checkpoint, the FLORES+ revision, the exemplar IDs and seed, the
  separator between exemplars, and the decoding settings of that table.
- **P2.** The base model's off-target-language rate on FLORES+ devtest and WMT24++, below the
  threshold of OPEN DECISION 2.
- **P3.** Measure, without gating: tokens per example (estimated at about 100), throughput,
  over-length rows per set, and the decoding-noise floor (one checkpoint decoded twice).

If P1 or P2 fails, the fallback of OPEN DECISION 3 applies before any stage-1 run.

The 8 exemplars and the prompt are fixed after the pilot and listed by ID in the registered text
before stage 1. The pilot touches no treatment set, so it cannot reveal a contrast.

*Stage 1, learning rate.* One LoRA run per rate on `ft_un_random` only, so the tuning cannot favour
a condition. The rate chosen is the one with the best (lowest) MetricX-24 on FLORES+ dev at the end
of training. If the best two are within the decoding-noise floor measured in P3, the smaller rate
is taken. If the best rate is at an edge of the grid, the grid is not extended (OPEN DECISION 10).
The rate is then frozen, and stage-1 runs are not reused as seeds.

**Recipe** (all stages unless stated; following ALMA, Tan et al. 2024 and Shang et al.):
- *Prompt:* `Translate this from English to French:\nEnglish: {src}\nFrench:` followed by the target
  and EOS. There is no chat template. The separator after `French:` is fixed in the pilot. Loss is on
  target tokens only. Newlines inside sources are normalised the same way for every system.
- *LoRA:* all linear layers, r = 64 (the memo's judgment call, to stay close to full fine-tuning),
  alpha = 32.
- *Optimisation:*
  - one epoch over the full set: 1,676 optimizer steps at an effective batch of 128 sequences
    (*derived*: 214,489 / 128, the last batch partial);
  - 1% warmup then cosine decay (OPEN DECISION 4), weight decay 0.01, gradient clipping 1.0, bf16;
  - max length 512, with the same over-length rule for every set and dropped rows counted per set;
  - data order shuffled per seed; the seed also sets the LoRA initialisation.
- *Checkpoints:* at 25%, 50% and 100% of the epoch (steps 419, 838 and 1,676, *derived*). The
  primary result is at 100%, and the trajectory is secondary.
- *Full fine-tuning (stage 3):* the same, with lr 2e-5 and 8-bit AdamW. The memo's arithmetic puts
  memory at about 17 GB plus activations, which fits one card (the arm runs on 4x B200, about
  180 GB per card; plan §6.5).
- *Decoding:* greedy, stopping at newline or EOS, with a fixed inference batch size. The maximum
  number of new tokens is fixed in the pilot.

**Evaluation.**
- **Primary test set: WMT24++ en→fr_FR** (google/wmt24pp, Apache-2.0). It has 998 rows at paragraph
  level: literary 206, news 149, social 531, speech 111, plus 1 canary. The reference is the
  post-edited `target`, and rows flagged `is_bad_source` are dropped, which includes the canary.
  WMT24, WMT25 and WMT26 have no en-fr (checked). WMT15 has an en-fr test set of 1,500 sentences
  (Chimoto et al. evaluate on it as "WMT15 newstest"; what kind of text it is, **to confirm**);
  WMT16-23 are **to check**. The French references appeared in February 2025, so this is the set
  least likely to be in pretraining.
- **Primary metric: MetricX-24-hybrid-XL** (google/metricx-24-hybrid-xl-v2p6, reference-based,
  scores 0-25, lower is better).
- **Secondary sets:** FLORES+ devtest (1,012 sentences); `heldout_un` (2,000, in-domain);
  newstest2014 (3,003), kept for continuity only, since it is almost certainly in pretraining.
- **Secondary metrics:** chrF and BLEU (sacrebleu).
- **COMET-22** (wmt22-comet-da) is reported but never decisive. It comes from the same family as the
  CometKiwi-22 that selected the training data, and Pombal et al. show that metrics favour systems
  trained on data the same or related metrics selected. In Q2 that bias would flatter the diverse
  half.
- **Reference point:** the base model, 8-shot, on every set.
- **Mechanism checks on the outputs, at no GPU cost:**
  - E0.4's within-set 8-gram repetitiveness statistic;
  - distinct output word types;
  - length ratio, off-target rate and untranslated-copy rate;
  - per-domain WMT24++ scores (news has only 149 paragraphs, so these are noisy);
  - truncation per domain. The segments are paragraphs and training is sentences, so a fine-tuned
    model may stop after one sentence.

**Measured or known before any run.**
- *Data* (word counts by `wc` on the local files):

  | set | English words | French words |
  | --- | --- | --- |
  | `ft_un_rep` | 5,515,154 | 6,123,541 |
  | `ft_un_div` | 5,507,661 | 6,236,269 |
  | `ft_un_random` | 5,453,246 | 6,140,023 |

  The source/French properties of the three sets are E0.5's and E0.6's tables above.
- *Published reference points* (8-shot en→fr, Shang et al.):
  - FLORES+: Qwen3-1.7B 39.7 spBLEU / 83.8 COMET; Qwen3-4B 46.46 / 86.65; Gemma3-4B 51.56 / 87.42;
  - WMT24++: Qwen3-1.7B 68.21 XCOMET / 55.75 CometKiwi; Gemma3-4B 78.16 / 68.84.

  French needs about 1.58x as many tokens as English with Qwen's tokenizer.
- *Estimates, not measurements (the pilot measures them):*
  - about 100 tokens per example and about 22M tokens per epoch (±25%), of which about 11M are
    target tokens;
  - per run: about 1 h of training plus 0.4 h of evaluation for Qwen LoRA, 1.5 + 0.4 h for full
    fine-tuning, 2 + 0.4 h for Gemma-3-4b-pt LoRA;
  - in total about 53 GPU-hours (the memo also rounds this to 55), $32-42 at $0.60-0.80 per
    GPU-hour, under $90 with 2x contingency, and about 14 h of wall-clock on a 4x RTX 5090 box. These are RTX 5090 figures; the arm now runs
    on 4x B200 (plan §6.5), so wall-clock and cost are re-measured in the pilot.
    This covers the pilot (about 2 h) and the 30 registered runs. If the amendment adds E0.6's
    sets, add about 7-14 GPU-hours (*derived*: 5-10 Qwen LoRA runs x 1.4 h), $4-11, and about
    2-4 h of wall-clock (*derived*: 7-14 GPU-hours over the four cards).
    Prices are Vast.ai RTX 5090 at $0.602 per GPU-hour for a single card and $0.801 in 4-GPU
    offers, and Runpod at $0.69 (computeprices.com, updated 16 October 2026).
- *Power* (two-sided t, α = 0.05): with 5 seeds, 79% at a gap of 2 seed-sds and 93% at 2.5; with 3
  seeds, 46% at 2 sds. E0.5's Q1 gap was about 20 seed-sds. The danger is that the LLM's absolute
  gap shrinks, not that its noise grows. ALMA reports that large parallel sets wash out an LLM's
  prior, so all three sets may converge to a similar UN-style translator.

**The contrasts**, on WMT24++ with MetricX-24, oriented so that positive is the registered
direction (MetricX is lower-is-better):
- **Q1-LLM** = MetricX(`ft_un_rep`) − MetricX(`ft_un_div`), LoRA, stage 2.
- **Q2-LLM** = MetricX(`ft_un_div`) − MetricX(`ft_un_random`), LoRA, stage 2.
- **F-Q1** = the same as Q1-LLM under full fine-tuning, stage 3.
- **G-Q1** = the same as Q1-LLM on the second model, stage 4 (a second family only under OPEN
  DECISION 1(a)).

**The rule.**
- E0.5's rule on the seed means of MetricX-24 (noise floor *and* exact Welch at 0.05,
  `probe_stats.py`).
- **chrF must agree** in the sense fixed by OPEN DECISION 7 (recommended: a called contrast whose
  chrF gap has the opposite sign is reported as "metrics disagree" and given no reading).
- A called gap smaller than the smallest effect of interest (OPEN DECISION 6) is reported as
  "detected, below the smallest effect of interest".
- A segment-level paired bootstrap for test-set uncertainty is reported beside each contrast and
  decides nothing.
- Outcomes are applied by `phase0/e10_report.py` (name to fix).

**Outcomes, stated before the runs.** Every outcome, including "not detected" and a reversal, is
registered and reported; a not-detected contrast is reported with its bound and extends no claim.

*Q1-LLM.*
- **YES.** The repetitive half does more damage when this LLM is LoRA-fine-tuned too. C1 extends to
  one base LLM under LoRA, on WMT24++ with MetricX-24.
- **NOT DETECTED.** Reported with its bound; C1 is not extended to this model and regime. This is
  not evidence of equality or of a boundary, and no account of the non-detection is offered.
- **REVERSED.** This is reported, and C1 is scoped to the Transformer-base arm.

*Q2-LLM.*
- **A, not detected.**
- **B, the diverse half is worse**, as in E0.5.
- **C, the diverse half is better**, as Pombal et al. and Fujita de Mello & Takada would predict for
  LLMs. This is not by itself evidence that QE selection helps, and COMET-22 may not be used to
  support it.

If Q1-LLM is NOT DETECTED or REVERSED, Q2-LLM is reported by its letter alone.

*F-Q1, read against Q1-LLM.*
- Both YES: LoRA did not hide the effect.
- Q1-LLM not detected and F-Q1 YES: the gap is detected under full fine-tuning and not under LoRA;
  the LLM claim is stated for full fine-tuning only. No reason for the difference is offered: no
  contrast tests LoRA against full fine-tuning, and the two regimes also differ in rate,
  optimizer and seeds (5 against 3).
- Q1-LLM YES and F-Q1 not detected: reported with its bound. At 3 seeds the power is low, so no
  claim is made that full fine-tuning removes the effect.
- Both not detected: reported with both bounds; no LLM claim is made.

*G-Q1.* It replicates if the gap clears the rule in the same direction. Not detected (at 3 seeds)
and reversed are reported with their bounds.

*Reported and deciding nothing:*
- all sets on FLORES+ devtest, `heldout_un` and newstest2014;
- chrF, BLEU and COMET-22 on every set;
- the 25% and 50% checkpoints;
- the mechanism checks;
- the per-domain WMT24++ scores.

**Tokens and familiarity.** One epoch over equal rows means repetitive text, which compresses into
fewer tokens, gets fewer applied tokens. For each deciding pair the report prints the exact
applied-target-token imbalance and its bound under E0.5's 2% rule. Here the slope is the steeper
set's FLORES+ dev MetricX change between the 50% and 100% checkpoints, per step. The LLM's
pretraining corpus is not in hand, so exposure cannot be measured the way E0.5 measured it (exact
pairs found in the v1.1 corpus; measured, not matched by design). Before fine-tuning, the base
model's mean per-token loss on each training set's target tokens is measured and reported, as a
familiarity covariate (OPEN DECISION 9).

**Contamination checks** (descriptive; they never change a verdict, and **only contrasts between
conditions are claimed, never absolute levels**):
- (a) WMT24++ canary: probe the base model with the canary row and record whether it completes it
  (procedure per the dataset card, **to check**).
- (b) For the 8-shot base model on every test set: the exact-match rate against references, and the
  share of segments with sentence-level chrF ≥ 90. The threshold of 90 is a proposal.
- (c) Named-entity-swap sensitivity on a fixed sample, with the procedure fixed before the pilot
  (OPEN DECISION 13).
- (d) Recorded facts: newstest2014 is assumed contaminated. FLORES contamination is model-specific.
  The WMT24++ French references date from February 2025, close to the Qwen3 and Gemma 3 releases;
  their pretraining cutoffs were not verified (**to check**). The UN corpus is almost certainly in
  pretraining, and templated, duplicated sentences are the most likely to be memorised, which could
  make the repetitive set *less* damaging here. The familiarity covariate is the measurement of
  that.

**Not to be done after seeing results:** more seeds or sets than registered; another learning rate
after stage 1; another prompt, exemplar set, decoding rule or maximum length; another primary
metric or test set; dropping segments or domains; using COMET-22 as decisive; pooling across models
or with the Transformer-base arms.

This is E1.0: an explanatory replication in a second paradigm, not a gate.

### OPEN DECISIONS (E1.0)

1. **The second model's 6 runs.** Options:
   - (a) Gemma-3-4b-pt with LoRA. It is a different family, but gated: the author accepts the
     licence and places the token on the box. Its full fine-tuning does not fit on one card (about
     64 GB by the memo's arithmetic), so it gets LoRA only;
   - (b) Qwen3-4B-Base: ungated, same family, so it shows less generality;
   - (c) the all-source pair (242,022 rows), which replicates E0.4 but adds little after E0.5;
   - (d) random UN text under full fine-tuning, which answers Q2 under full fine-tuning.

   **Recommendation: (a)**, because a second family is what the generality sentence needs. Fall back
   to (b) if the author prefers not to handle a gated model. FLORES+ is gated too and is needed for
   stages 0 and 1 in every option, so a token is needed on the box whichever is chosen; the gating
   argument against Gemma concerns only a second licence, not whether a token is needed at all.
   Also add (d) (3 runs) if the budget allows, since Q2 under full fine-tuning is otherwise
   unanswered.
2. **Pilot-gate tolerances.** The gate needs a tolerance on P1 (spBLEU and COMET against 39.7 /
   83.8) and a threshold on P2 (off-target rate). **Recommendation (a proposal, not from a source):
   ±1.5 spBLEU and ±1.0 COMET, and off-target ≤ 2%, fixed before the pilot.** Shang et al.'s evaluation setup
   (base or instruct model, split, tokenizer, COMET model) is read before this decision is taken
   (plan §6.2, by Fri 20 Nov), so the gate is registered against a known reference. If the paper
   does not say, record that and state in the registration which reading the tolerance assumes.
3. **Fallback if the gate fails.** The memo says Gemma-3-4b-pt becomes primary. On a 32 GB card
   stage 3 could not run for Gemma; on the B200 cards now planned (about 180 GB each, plan §6.5) it
   can, so that constraint is gone. The options are Gemma-3-4b-pt or Qwen3-4B-Base as primary, or
   keeping Qwen3-1.7B-Base for stage 3 only. **Recommendation: Qwen3-4B-Base as primary if the
   failure is Qwen-specific; Gemma-3-4b-pt if the gate shows a pipeline problem that Gemma's
   published numbers can check.** Either way, it is re-registered before stage 1.
4. **Learning-rate schedule.** Warmup plus cosine (LLM practice), or a fixed rate to mirror the
   Transformer-base arm. **Recommendation: warmup plus cosine**, and state that the two arms differ in
   schedule.
5. **Paragraph-level scoring.** Accept WMT24++ paragraphs as the primary unit, or also register a
   sentence-split variant. **Recommendation: paragraphs primary**, with length ratio and truncation
   per domain reported. A sentence-split variant is reported only if its splitter is fixed before
   any run.
6. **Smallest effect of interest** on MetricX-24. The memo suggests something like 0.2 MetricX; it
   is the author's call. **Recommendation: fix it before the pilot** and use it only to label
   detected gaps, never to change a verdict.
7. **Metric agreement.** Options:
   - (a) MetricX decides, and a called contrast whose chrF gap has the opposite sign is reported as
     "metrics disagree";
   - (b) both MetricX and chrF must clear the rule, which costs power.

   **Recommendation: (a).**
8. **Seed-sd pilot and reallocation.** The memo suggests running 2 seeds of random UN text in the
   pilot, and moving the 6 second-model runs into extra core seeds if the sd is large. Its "8 seeds
   for the core triple" would need 9 runs, not 6 (**to check** what was meant). An sd from 2 runs is
   too noisy to steer by. **Recommendation: no adaptive reallocation; fix 5 seeds now.**
9. **Familiarity covariate.** Report it only, or use it in the analysis. **Recommendation: report
   it only.**
10. **Learning-rate grid edge.** If the best rate is 1e-4 or 4e-4, extend the grid once, or keep
    it. **Recommendation: keep it and record the fact.** An extension after seeing dev scores on
    the random set is allowed only if its rule is registered now.
11. **The vocabulary-matched set(s), after E0.6.** Options:
    - (a) A_narrow only (5 runs, as the memo says);
    - (b) R0 and A_narrow (10 runs), so that N and S can both be read in the LLM.

    The trade-off: (a) is the llm memo's proposal and costs about 7 GPU-hours; (b) costs about 14
    (*derived*: 1.4 h per Qwen LoRA run) but adds R0, without which only S, not N, has an LLM
    counterpart. **Recommendation: decide by an amendment registered after E0.6 reports and before
    E1.0's first run, so these runs join stage 2's session, using E0.6's files unchanged.** Take (b)
    if E0.6's precondition P holds and its bridge Q2′ replicates, the two conditions under which
    E0.6 gives N and S a reading (E0.6, *Bridges* and *Joint readings*); otherwise add nothing, so
    the LLM arm never adds sets for a reading the Transformer-base arm withholds. The budget line
    is therefore "+5 or +10, about 7-14 GPU-hours" (the plan's §3.1 and §3.5 carry it as a cost).
12. **Disjointness.** For the six E0.5 training sets this is already checked: E0.5's second
    pre-flight found that no row of the in-domain test set shares a source or a target with any of
    them (message of commit `0fb52a6`), and a scratch recount on the run-of-record files in
    `e05_results/data/phase0_e05/` (2026-10-17, exact lines) finds none either. The check is kept
    only for E0.6's new sets, if OPEN DECISION 11's amendment adds them to E1.0. This is a check,
    not a choice.
13. **Contamination-probe procedures.** The entity-swap sample size, which entities are swapped and
    how sensitivity is scored. **Recommendation: 100 FLORES+ devtest segments with a fixed list of
    person and place names, scored as the change in MetricX against the unswapped reference
    translation with the same swap applied.** This is a proposal, fixed before the pilot.
14. **Optional runs beyond the 30:** the all-source pair, 3 seeds each; random UN text under full
    fine-tuning, 3 runs. **Recommendation: only the latter** (see OPEN DECISION 1).
15. **Plan update.** Done in the new plan: the previous plan's E3.1 (100 GPU-hours, R/N/Q/D/C
    conditions) is replaced by this design at about 53-55 GPU-hours (§3.5), and the citation is
    corrected (§6.2). Nothing is left to decide.
