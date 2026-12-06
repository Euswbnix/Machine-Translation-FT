# E0.6 dry run of 2026-12-05: every value for the registered text

All values below were written by a script from the dry run manifest and the three measurement reports. Exact as recorded; shares are fractions unless a percent sign is shown.

## Files and sha256
- `dryrun_20261205/dry_run_manifest.json`: 89dc68796dc324f9c52f1c0faa1fb825cb73bbc377ebdc06ad64cd7e13e625d9
- `measure_20261205/measure_report.json`: db33fc264ba6459998ed245a7b1bdc9cbe866c8ab94e52c9df1d5abc6aba2479
- `describe_20261205/describe_n1.json`: 990515ef36d27445383243ab3931cb36085ff22a36f2444e0fab89c2c1f202ee
- `describe_20261205/describe_n2.json`: 652f07603c3e2b0c98cb7349ece15e80bd8614ea3bc008ac27d6806a358fb9fb
- decisions file sha256 recorded in the manifest: 3d0d016bf4f0378e0aa39b8af128689a2685445cd30398d89c8317bdfdbc7602
- interpreter of the dry run: {"python": "3.14.3", "unidata_version": "16.0.0", "numpy": "2.4.5", "machine": "arm64"}; unidata: {"interpreter": "16.0.0", "od10_unidata": "15.0.0", "equal": false}

## Checks of the dry run (all must be ok)
- ok: every input has its pinned sha256
- ok: median rep over ft_topk is 0.0 (spec D4)
- ok: diverse UN candidates = 486,475 (pinned inputs)
- ok: repetitive UN candidates = 227,406 (pinned inputs)
- ok: RU0 (UN rows of ft_random with rep_rand = 0) = 450,709 (pinned inputs)
- ok: pretraining lines = 9,312,233 (pinned inputs)
- ok: pretraining word types below 10**7 (value 704146)
- ok: rows of each anchor = 214,489 (pinned inputs)
- ok: E0.5's UN split recomputed in ascending order reproduces all six anchor files byte for byte
- ok: A_narrow capped pool at 42,000 / 58,000 (top-band rows kept) = 402,010 (pinned inputs)
- ok: repetitive candidates after OD 4(a) dedup = 207,561 (pinned inputs)
- ok: diverse candidates after OD 4(a) dedup = 486,223 (pinned inputs)
- ok: every set: ascending, UN only, its shared histogram, no duplicate source (new sets), French tokens above budget
- ok: no set shares a source or target line with heldout_un
- ok: fast source/French type counts equal the literal definitions on every set
- ok: the rebuilt Dice lexicon was compared with lex.pkl entry by entry (value {'entries_built': 12340, 'entries_lex_pkl': 12340, 'only_in_built': 0, 'only_in_lex_pkl': 0, 'entries_with_other_translations': 0, 'entries_with_same_translations_in_another_order': 0, 'max_abs_dice_difference_on_shared_translations': 0.0, 'identical': True, 'examples': {'only_in_built': [], 'only_in_lex_pkl': [], 'other_translations': []}})

## Pools, median rep, QE, lexicon
- median_rep: 0.0
- pools.diverse_candidates: 486475
- pools.repetitive_candidates: 227406
- pools.RU0: 450709
- pools.RU0_rows_in_top_band: 35229
- pools.ft_random_un_rows: 617634
- pools.pretraining_lines: 9312233
- pools.pretraining_word_types: 704146
- qe.threshold: 0.895936
- qe.conflicting_duplicate_scores: 1662
- qe.matched.ft_topk: 926999
- qe.matched.ft_random: 926999
- lexicon_entries: 12340
- lexicon_vs_lex_pkl.entries_built: 12340
- lexicon_vs_lex_pkl.entries_lex_pkl: 12340
- lexicon_vs_lex_pkl.only_in_built: 0
- lexicon_vs_lex_pkl.only_in_lex_pkl: 0
- lexicon_vs_lex_pkl.entries_with_other_translations: 0
- lexicon_vs_lex_pkl.entries_with_same_translations_in_another_order: 0
- lexicon_vs_lex_pkl.max_abs_dice_difference_on_shared_translations: 0.0
- lexicon_vs_lex_pkl.identical: True
- lexicon_vs_lex_pkl.examples.only_in_built: []
- lexicon_vs_lex_pkl.examples.only_in_lex_pkl: []
- lexicon_vs_lex_pkl.examples.other_translations: []

## Per set: everything the manifest records (set name on disk = draft name)

### ft_un_div = ft_un_div
- draft_name: ft_un_div
- build.rule: E0.5's UN split (anchor)
- parent: ft_topk
- rows: 214489
- len_mean: 26.138860267892525
- len_median: 26
- sources.un: 214489
- source_words: 5606498
- source_word_types: 33874
- french_tokens: 6656806
- french_budget: 6500000
- french_word_types_at_budget: 43021
- parent_repeated_8gram_share.statistic: rep (over ft_topk)
- parent_repeated_8gram_share.mean: 0.0
- parent_repeated_8gram_share.rows_above_zero: 0.0
- within_set_repeated_8gram_share.mean: 0.0
- within_set_repeated_8gram_share.rows_above_zero: 0.0
- duplicate_source_fraction: 0.0
- duplicate_source_fraction_a17: 0.0001352050687913886
- top_band_rows_exact_pair.rows: 214489
- top_band_rows_exact_pair.share: 1.0
- qe.mean: 0.8990093671889933
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 1.0
- literalness: 0.7833132892671425
- literalness_with_lex_pkl: 0.7833132892671425
- source_in_pretraining: 0.3678230585251458
- pair_in_pretraining: 0.3672822382499802
- news_coverage.k1: 97.44081614963648
- news_coverage.k5: 94.98317645318424
- news_coverage.k20: 91.50648766422539
- heldout_un_coverage_k5: 97.74639527982404
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_rep = ft_un_rep
- draft_name: ft_un_rep
- build.rule: E0.5's UN split (anchor)
- parent: ft_topk
- rows: 214489
- len_mean: 26.138860267892525
- len_median: 26
- sources.un: 214489
- source_words: 5606498
- source_word_types: 25134
- french_tokens: 6576020
- french_budget: 6500000
- french_word_types_at_budget: 32684
- parent_repeated_8gram_share.statistic: rep (over ft_topk)
- parent_repeated_8gram_share.mean: 0.43319171142447993
- parent_repeated_8gram_share.rows_above_zero: 1.0
- within_set_repeated_8gram_share.mean: 0.42075110104046104
- within_set_repeated_8gram_share.rows_above_zero: 0.9725393843040901
- duplicate_source_fraction: 0.0844612078008663
- duplicate_source_fraction_a17: 0.11749320477973224
- top_band_rows_exact_pair.rows: 214489
- top_band_rows_exact_pair.share: 1.0
- qe.mean: 0.8992637008657787
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 1.0
- literalness: 0.8104680566239711
- literalness_with_lex_pkl: 0.8104680566239711
- source_in_pretraining: 0.38285879462350053
- pair_in_pretraining: 0.3670677750374145
- news_coverage.k1: 96.1451476106738
- news_coverage.k5: 93.2191070554786
- news_coverage.k20: 89.30454844689984
- heldout_un_coverage_k5: 97.13368013127116
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_random = ft_un_random
- draft_name: ft_un_random
- build.rule: E0.5's matched random UN draw (anchor)
- build.tightest_bucket_slack: 1.664825452938577
- parent: ft_random
- rows: 214489
- len_mean: 26.138860267892525
- len_median: 26
- sources.un: 214489
- source_words: 5606498
- source_word_types: 58441
- french_tokens: 6661746
- french_budget: 6500000
- french_word_types_at_budget: 69320
- parent_repeated_8gram_share.statistic: rep_rand (over ft_random)
- parent_repeated_8gram_share.mean: 0.08662713559666128
- parent_repeated_8gram_share.rows_above_zero: 0.25468905165299854
- within_set_repeated_8gram_share.mean: 0.05518916306830227
- within_set_repeated_8gram_share.rows_above_zero: 0.18197203586197894
- duplicate_source_fraction: 0.002270512706945338
- duplicate_source_fraction_a17: 0.007002690114644605
- top_band_rows_exact_pair.rows: 18947
- top_band_rows_exact_pair.share: 0.08833553235830276
- qe.mean: 0.8628864398267511
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 0.08833553235830276
- literalness: 0.7140797812169103
- literalness_with_lex_pkl: 0.7140797812169103
- source_in_pretraining: 0.38891971150035665
- pair_in_pretraining: 0.37919427103487824
- news_coverage.k1: 98.1266386827055
- news_coverage.k5: 95.59081918821333
- news_coverage.k20: 91.83826151759844
- heldout_un_coverage_k5: 98.80773661976748
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_r0 = R0
- draft_name: R0
- build.pool_rows: 450709
- build.tightest_bucket_slack: 1.2025073746312684
- build.seed: 42
- build.od6_topband: keep
- parent: ft_random
- rows: 214489
- len_mean: 26.138860267892525
- len_median: 26
- sources.un: 214489
- source_words: 5606498
- source_word_types: 62000
- french_tokens: 6716886
- french_budget: 6500000
- french_word_types_at_budget: 72574
- parent_repeated_8gram_share.statistic: rep_rand (over ft_random)
- parent_repeated_8gram_share.mean: 0.0
- parent_repeated_8gram_share.rows_above_zero: 0.0
- within_set_repeated_8gram_share.mean: 0.0
- within_set_repeated_8gram_share.rows_above_zero: 0.0
- duplicate_source_fraction: 0.0
- duplicate_source_fraction_a17: 0.00037297950011427883
- top_band_rows_exact_pair.rows: 19488
- top_band_rows_exact_pair.share: 0.0908578062278252
- qe.mean: 0.861314802474719
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 0.0908578062278252
- literalness: 0.693279852603794
- literalness_with_lex_pkl: 0.693279852603794
- source_in_pretraining: 0.3816512734918807
- pair_in_pretraining: 0.376532129852813
- news_coverage.k1: 98.28304670232092
- news_coverage.k5: 96.00433196948445
- news_coverage.k20: 92.47493416215056
- heldout_un_coverage_k5: 98.84963167265998
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_a_narrow = A_narrow
- draft_name: A_narrow
- build.pool_rows: 450709
- build.pool_source_types: 91142
- build.pool_french_types: 105953
- build.capped_pool_rows: 402010
- build.caps: [42000, 58000]
- build.seed: 42
- build.od6_topband: keep
- build.nn_match.near_tie_neighbour_choices: 2
- build.nn_match.near_tie_target_order: 4
- parent: ft_random
- rows: 214489
- len_mean: 26.138860267892525
- len_median: 26
- sources.un: 214489
- source_words: 5606498
- source_word_types: 33562
- french_tokens: 6715356
- french_budget: 6500000
- french_word_types_at_budget: 43703
- parent_repeated_8gram_share.statistic: rep_rand (over ft_random)
- parent_repeated_8gram_share.mean: 0.0
- parent_repeated_8gram_share.rows_above_zero: 0.0
- within_set_repeated_8gram_share.mean: 0.0
- within_set_repeated_8gram_share.rows_above_zero: 0.0
- duplicate_source_fraction: 0.0
- duplicate_source_fraction_a17: 0.00013986731254278517
- top_band_rows_exact_pair.rows: 25090
- top_band_rows_exact_pair.share: 0.11697569572332381
- qe.mean: 0.8664024138440666
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 0.11697569572332381
- literalness: 0.6980168924746385
- literalness_with_lex_pkl: 0.6980168924746385
- source_in_pretraining: 0.3825930467296691
- pair_in_pretraining: 0.37755316123437566
- news_coverage.k1: 97.47645587175317
- news_coverage.k5: 95.2901816681569
- news_coverage.k20: 91.96268579202624
- heldout_un_coverage_k5: 98.5546206752086
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_rep_dedup = rep_dedup
- draft_name: rep_dedup
- build.od4_duplicate: a
- build.repetitive_candidates: 227406
- build.repetitive_after_dedup: 207561
- build.repetitive_removed: 19845
- build.diverse_after_dedup: 486223
- build.diverse_removed: 252
- build.diverse_removed_lengths.3: 5
- build.diverse_removed_lengths.4: 16
- build.diverse_removed_lengths.5: 66
- build.diverse_removed_lengths.6: 65
- build.diverse_removed_lengths.7: 100
- build.diverse_removed_with_8_or_more_tokens: 0
- parent: ft_topk
- rows: 198333
- len_mean: 26.435187286029052
- len_median: 26
- sources.un: 198333
- source_words: 5242970
- source_word_types: 25256
- french_tokens: 6131873
- french_budget: 6000000
- french_word_types_at_budget: 32562
- parent_repeated_8gram_share.statistic: rep (over ft_topk)
- parent_repeated_8gram_share.mean: 0.3783600205001839
- parent_repeated_8gram_share.rows_above_zero: 1.0
- within_set_repeated_8gram_share.mean: 0.31593862923800287
- within_set_repeated_8gram_share.rows_above_zero: 0.9414772125667438
- duplicate_source_fraction: 0.0
- duplicate_source_fraction_a17: 0.036055522782391214
- top_band_rows_exact_pair.rows: 198333
- top_band_rows_exact_pair.share: 1.0
- qe.mean: 0.8993011987314264
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 1.0
- literalness: 0.8109784197960462
- literalness_with_lex_pkl: 0.8109784197960462
- source_in_pretraining: 0.37311491279817277
- pair_in_pretraining: 0.3666006161354893
- news_coverage.k1: 96.20880034806838
- news_coverage.k5: 93.07749242595375
- news_coverage.k20: 89.04277081406984
- heldout_un_coverage_k5: 97.06385504311699
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_div_dd = div_dd
- draft_name: div_dd
- build.od4_duplicate: a
- build.repetitive_candidates: 227406
- build.repetitive_after_dedup: 207561
- build.repetitive_removed: 19845
- build.diverse_after_dedup: 486223
- build.diverse_removed: 252
- build.diverse_removed_lengths.3: 5
- build.diverse_removed_lengths.4: 16
- build.diverse_removed_lengths.5: 66
- build.diverse_removed_lengths.6: 65
- build.diverse_removed_lengths.7: 100
- build.diverse_removed_with_8_or_more_tokens: 0
- parent: ft_topk
- rows: 198333
- len_mean: 26.435187286029052
- len_median: 26
- sources.un: 198333
- source_words: 5242970
- source_word_types: 33098
- french_tokens: 6219966
- french_budget: 6000000
- french_word_types_at_budget: 41813
- parent_repeated_8gram_share.statistic: rep (over ft_topk)
- parent_repeated_8gram_share.mean: 0.0
- parent_repeated_8gram_share.rows_above_zero: 0.0
- within_set_repeated_8gram_share.mean: 0.0
- within_set_repeated_8gram_share.rows_above_zero: 0.0
- duplicate_source_fraction: 0.0
- duplicate_source_fraction_a17: 7.058835393003449e-05
- top_band_rows_exact_pair.rows: 198333
- top_band_rows_exact_pair.share: 1.0
- qe.mean: 0.8990001069413562
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 1.0
- literalness: 0.7832205479596497
- literalness_with_lex_pkl: 0.7832205479596497
- source_in_pretraining: 0.36897541004270595
- pair_in_pretraining: 0.3685518799191259
- news_coverage.k1: 97.43682120795899
- news_coverage.k5: 94.8980236660345
- news_coverage.k20: 91.29744326153818
- heldout_un_coverage_k5: 97.68006144607757
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_div_narrow = div_narrow
- draft_name: div_narrow
- build.rule: c2
- build.chosen.k: 145
- build.chosen.q: 0.725
- build.chosen.lambda: 0.55
- build.max_relative_deviation.float: 0.0027230449149430913
- build.max_relative_deviation.exact: 89/32684
- build.measures: ['src_types', 'fr_types']
- build.targets.src_types: 25134
- build.targets.fr_types: 32684
- build.targets.nc_cov5: 93.2191070554786
- build.forced.rows: 30197
- build.forced.smallest_caps_keeping_every_forced_row.Ke: 43502
- build.forced.smallest_caps_keeping_every_forced_row.Kf: 54948
- build.forced.candidate_pool_source_types: 43555
- build.forced.candidate_pool_french_types: 54950
- parent: ft_topk
- rows: 214489
- len_mean: 26.138860267892525
- len_median: 26
- sources.un: 214489
- source_words: 5606498
- source_word_types: 25068
- french_tokens: 6667332
- french_budget: 6500000
- french_word_types_at_budget: 32773
- parent_repeated_8gram_share.statistic: rep (over ft_topk)
- parent_repeated_8gram_share.mean: 0.0
- parent_repeated_8gram_share.rows_above_zero: 0.0
- within_set_repeated_8gram_share.mean: 0.0
- within_set_repeated_8gram_share.rows_above_zero: 0.0
- duplicate_source_fraction: 0.0
- duplicate_source_fraction_a17: 0.00011655609378569132
- top_band_rows_exact_pair.rows: 214489
- top_band_rows_exact_pair.share: 1.0
- qe.mean: 0.8990282384551189
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 1.0
- literalness: 0.783899193960069
- literalness_with_lex_pkl: 0.783899193960069
- source_in_pretraining: 0.37135237704497664
- pair_in_pretraining: 0.37082554350106534
- news_coverage.k1: 97.00166310632622
- news_coverage.k5: 94.5872172035263
- news_coverage.k20: 91.21609172192397
- heldout_un_coverage_k5: 97.50898998009986
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

### ft_un_div_narrow_dd = div_narrow_dd
- draft_name: div_narrow_dd
- build.rule: c2
- build.chosen.k: 161
- build.chosen.q: 0.805
- build.chosen.lambda: 0.6
- build.max_relative_deviation.float: 0.0027332473435292674
- build.max_relative_deviation.exact: 89/32562
- build.measures: ['src_types', 'fr_types']
- build.targets.src_types: 25256
- build.targets.fr_types: 32562
- build.targets.nc_cov5: 93.07749242595375
- build.forced.rows: 25238
- build.forced.smallest_caps_keeping_every_forced_row.Ke: 43502
- build.forced.smallest_caps_keeping_every_forced_row.Kf: 54932
- build.forced.candidate_pool_source_types: 43555
- build.forced.candidate_pool_french_types: 54950
- parent: ft_topk
- rows: 198333
- len_mean: 26.435187286029052
- len_median: 26
- sources.un: 198333
- source_words: 5242970
- source_word_types: 25206
- french_tokens: 6229366
- french_budget: 6000000
- french_word_types_at_budget: 32651
- parent_repeated_8gram_share.statistic: rep (over ft_topk)
- parent_repeated_8gram_share.mean: 0.0
- parent_repeated_8gram_share.rows_above_zero: 0.0
- within_set_repeated_8gram_share.mean: 0.0
- within_set_repeated_8gram_share.rows_above_zero: 0.0
- duplicate_source_fraction: 0.0
- duplicate_source_fraction_a17: 0.0001865549353864404
- top_band_rows_exact_pair.rows: 198333
- top_band_rows_exact_pair.share: 1.0
- qe.mean: 0.8990186265724818
- qe.unmatched_rows: 0
- qe.share_at_or_above_top_band_threshold: 1.0
- literalness: 0.7835547508071158
- literalness_with_lex_pkl: 0.7835547508071158
- source_in_pretraining: 0.3717888601493448
- pair_in_pretraining: 0.3713149097729576
- news_coverage.k1: 97.03812602854616
- news_coverage.k5: 94.61055734762989
- news_coverage.k20: 91.10633977874802
- heldout_un_coverage_k5: 97.48629682644975
- heldout_un_shared_lines.source: 0
- heldout_un_shared_lines.target: 0

## Rule c2 grids
- ft_un_div_narrow = div_narrow: targets {'src_types': 25134, 'fr_types': 32684, 'nc_cov5': 93.2191070554786}, tolerance {'float': 0.02, 'exact': '1/50'}, forced rows 30197, grid points 4221, feasible points 4221
- ft_un_div_narrow_dd = div_narrow_dd: targets {'src_types': 25256, 'fr_types': 32562, 'nc_cov5': 93.07749242595375}, tolerance {'float': 0.02, 'exact': '1/50'}, forced rows 25238, grid points 4221, feasible points 4221

## Overlaps (rows shared by two sets)
- ft_un_div & ft_un_rep: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_div & ft_un_random: {'exact_pairs': 6137, 'source_lines': 6189}
- ft_un_div & ft_un_r0: {'exact_pairs': 8029, 'source_lines': 8089}
- ft_un_div & ft_un_a_narrow: {'exact_pairs': 11284, 'source_lines': 11381}
- ft_un_div & ft_un_rep_dedup: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_div & ft_un_div_dd: {'exact_pairs': 122026, 'source_lines': 122026}
- ft_un_div & ft_un_div_narrow: {'exact_pairs': 126893, 'source_lines': 126893}
- ft_un_div & ft_un_div_narrow_dd: {'exact_pairs': 119195, 'source_lines': 119195}
- ft_un_rep & ft_un_random: {'exact_pairs': 6347, 'source_lines': 6564}
- ft_un_rep & ft_un_r0: {'exact_pairs': 3747, 'source_lines': 3827}
- ft_un_rep & ft_un_a_narrow: {'exact_pairs': 4462, 'source_lines': 4548}
- ft_un_rep & ft_un_rep_dedup: {'exact_pairs': 190779, 'source_lines': 191150}
- ft_un_rep & ft_un_div_dd: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_rep & ft_un_div_narrow: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_rep & ft_un_div_narrow_dd: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_random & ft_un_r0: {'exact_pairs': 101629, 'source_lines': 101629}
- ft_un_random & ft_un_a_narrow: {'exact_pairs': 101312, 'source_lines': 101312}
- ft_un_random & ft_un_rep_dedup: {'exact_pairs': 5867, 'source_lines': 6601}
- ft_un_random & ft_un_div_dd: {'exact_pairs': 5847, 'source_lines': 5896}
- ft_un_random & ft_un_div_narrow: {'exact_pairs': 6213, 'source_lines': 6277}
- ft_un_random & ft_un_div_narrow_dd: {'exact_pairs': 5773, 'source_lines': 5838}
- ft_un_r0 & ft_un_a_narrow: {'exact_pairs': 136916, 'source_lines': 136916}
- ft_un_r0 & ft_un_rep_dedup: {'exact_pairs': 3424, 'source_lines': 3821}
- ft_un_r0 & ft_un_div_dd: {'exact_pairs': 7508, 'source_lines': 7563}
- ft_un_r0 & ft_un_div_narrow: {'exact_pairs': 8071, 'source_lines': 8133}
- ft_un_r0 & ft_un_div_narrow_dd: {'exact_pairs': 7441, 'source_lines': 7509}
- ft_un_a_narrow & ft_un_rep_dedup: {'exact_pairs': 4098, 'source_lines': 4561}
- ft_un_a_narrow & ft_un_div_dd: {'exact_pairs': 9741, 'source_lines': 9816}
- ft_un_a_narrow & ft_un_div_narrow: {'exact_pairs': 10739, 'source_lines': 10824}
- ft_un_a_narrow & ft_un_div_narrow_dd: {'exact_pairs': 9950, 'source_lines': 10038}
- ft_un_rep_dedup & ft_un_div_dd: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_rep_dedup & ft_un_div_narrow: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_rep_dedup & ft_un_div_narrow_dd: {'exact_pairs': 0, 'source_lines': 0}
- ft_un_div_dd & ft_un_div_narrow: {'exact_pairs': 119537, 'source_lines': 119537}
- ft_un_div_dd & ft_un_div_narrow_dd: {'exact_pairs': 111995, 'source_lines': 111995}
- ft_un_div_narrow & ft_un_div_narrow_dd: {'exact_pairs': 127407, 'source_lines': 127407}

## Subword pieces (measure report; model vocabulary 32000 ids, 31996 countable)
trainer tokenisation check: {"file": "Machine_translation/src/data/dataset.py", "sha256": "593d4550c323c71c94eb4bf37521680f8d2fd07fd6dfdf40f86ceee3fda2cb83", "lines_found": {"strip": "src_line = src_line.strip()", "encode": "sp.encode(src_lines, add_bos=True, add_eos=True, out_type=int)", "length filter": "if len(src_ids) > max_tokens or len(tgt_ids) > max_tokens:"}} 

| set | rows kept by trainer | rows over 256 | CR rows | source piece types | source vocab share | target piece types | target vocab share | source piece tokens kept | target piece tokens kept | source profile (types seen 1 / 2-5 / 6-20 / 21-100 / >100 times) | target profile | newstest2014 coverage k1 / k5 / k20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ft_un_div` | 214,489 | 0 | 0 | 18,576 | 58.06% | 20,307 | 63.47% | 6,447,618 | 7,904,543 | 1266 / 2476 / 3821 / 5728 / 5285 | 1429 / 2578 / 3779 / 6333 / 6188 | 93.96 / 90.18 / 85.62 |
| `ft_un_rep` | 214,489 | 0 | 0 | 17,310 | 54.10% | 18,979 | 59.32% | 6,358,582 | 7,731,883 | 1129 / 2628 / 3876 / 5126 / 4551 | 1215 / 2645 / 3920 / 5820 / 5379 | 91.83 / 87.99 / 83.33 |
| `ft_un_random` | 214,489 | 0 | 0 | 20,805 | 65.02% | 24,300 | 75.95% | 6,679,708 | 8,109,783 | 1217 / 1941 / 3463 / 7833 / 6351 | 1790 / 2775 / 4128 / 8560 / 7047 | 95.76 / 92.23 / 87.36 |
| `R0` | 214,489 | 0 | 0 | 20,958 | 65.50% | 24,471 | 76.48% | 6,690,150 | 8,194,797 | 1247 / 1906 / 3518 / 7803 / 6484 | 1826 / 2794 / 4098 / 8481 / 7272 | 96.09 / 92.68 / 88.08 |
| `A_narrow` | 214,489 | 0 | 0 | 19,410 | 60.66% | 22,283 | 69.64% | 6,526,070 | 8,045,971 | 825 / 2037 / 3554 / 6991 / 6003 | 1413 / 2570 / 3851 / 7591 / 6858 | 94.64 / 91.51 / 87.16 |
| `rep_dedup` | 198,333 | 0 | 0 | 17,347 | 54.22% | 18,993 | 59.36% | 5,945,672 | 7,208,438 | 1261 / 2701 / 3927 / 5075 / 4383 | 1339 / 2714 / 3989 / 5834 / 5117 | 91.86 / 87.79 / 83.06 |
| `div_dd` | 198,333 | 0 | 0 | 18,529 | 57.91% | 20,221 | 63.20% | 6,027,178 | 7,384,408 | 1342 / 2545 / 3923 / 5682 / 5037 | 1488 / 2608 / 3856 / 6343 / 5926 | 93.97 / 90.04 / 85.39 |
| `div_narrow` | 214,489 | 0 | 0 | 17,864 | 55.83% | 19,426 | 60.71% | 6,378,856 | 7,841,908 | 1335 / 2495 / 3659 / 5345 / 5030 | 1443 / 2587 / 3429 / 5995 / 5972 | 93.25 / 89.70 / 85.26 |
| `div_narrow_dd` | 198,333 | 0 | 0 | 17,854 | 55.80% | 19,426 | 60.71% | 5,974,278 | 7,337,697 | 1325 / 2510 / 3748 / 5384 / 4887 | 1484 / 2582 / 3546 / 6043 / 5771 | 93.30 / 89.60 / 85.10 |

newstest2014 itself: {"lines": 3003, "tokens": 63666, "types": 9267} ; definition: "arms.cover: % of newstest2014 English \\w+ tokens whose type occurs at least k times in the set's source (descriptive only; no test set defines a set)"

### Piece-level applied-token imbalance of each contrast pair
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

## N1 table, Source side (N1): paste as is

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

## N1 table, French side (N1): paste as is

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

## N2 table: paste as is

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

distinct source bigrams over the band: 1,661,471; QE summary: {"rows_matched": 926999, "min": 0.895936, "max": 0.914479, "conflicting_duplicate_scores": 259}
