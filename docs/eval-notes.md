# Eval notes

## min_sem calibration

`decide` returns `no_results` when the best hit has no keyword match (`kw == 0`) and its
semantic similarity is below `min_sem`. Dense cosine is rarely near zero (unrelated text still
scores about 0.2 with all-MiniLM-L6-v2), so the value has to come from measurement.

Measured with `HybridSearch` over the real catalog, `SentenceTransformerEmbedder`
(all-MiniLM-L6-v2) and the untuned weights (`w_sem 0.5, w_kw 0.5, exact_bonus 0.2,
both_bonus 0.1, both_threshold 0.3`). "Best hit" is the top-ranked product; `min_sem` only
matters for rows where its `kw` is 0.

| query | expected | best hit | sem | kw | `min_sem` applies? |
|---|---|---|---|---|---|
| hex bolt m12 50 | P-0001 | P-0001 | 0.729 | 1.00 | no |
| FST-HB-M12X50 | P-0001 | P-0001 | 0.414 | 1.00 | no |
| 18 watt led panel | P-0032 | P-0032 | 0.755 | 0.75 | no |
| heavy duty galvanised hex bolt m12 | P-0002 | P-0002 | 0.755 | 0.50 | no |
| CBL-PVC-25 | P-0011 | P-0011 | 0.290 | 1.00 | no |
| mcb 63 amp c curve | P-0024 | P-0024 | 0.742 | 0.80 | no |
| armoured cable 6mm | P-0022 | P-0022 | 0.770 | 0.67 | no |
| brass cable gland pg16 | P-0018 | P-0018 | 0.771 | 0.75 | no |
| TORQMAX | P-0043 | P-0042 | 0.512 | 1.00 | no |
| wd40 | P-0055 | P-0055 | 0.408 | 0.00 | yes |
| elcb | P-0026 | P-0026 | 0.331 | 0.00 | yes |
| hard hat with vents | P-0049 | P-0049 | 0.517 | 0.00 | yes |
| rust loosener can | P-0055 | P-0055 | 0.167 | 0.33 | no ("can" is inside "lubricant") |
| disposable hand protection | P-0050 | P-0029 | 0.201 | 0.33 | no ("protection" is in P-0029's name) |
| fluorescent worker jacket | P-0052 | P-0052 | 0.390 | 0.00 | yes |
| spike arrestor for switchboard | P-0029 | P-0029 | 0.430 | 0.00 | yes |
| dynabolt | P-0007 | P-0017 | 0.247 | 0.00 | yes |
| tape measure 5m | P-0041 | P-0041 | 0.697 | 0.67 | no |
| 8 way distribution board | P-0028 | P-0028 | 0.612 | 1.00 | no |
| steel toe boots size 7 | P-0053 | P-0053 | 0.774 | 0.60 | no |
| *off-catalog:* pizza | none | P-0016 | 0.212 | 0.00 | yes |
| *off-catalog:* iphone charger | none | P-0047 | 0.261 | 0.00 | yes |
| *off-catalog:* banana bread recipe | none | P-0004 | 0.201 | 0.00 | yes |

**Gap.** Off-catalog best `sem` ranges 0.201 to 0.261. Eval queries with `kw == 0` range
0.247 (`dynabolt`) to 0.517. The two groups overlap: `dynabolt` (0.247) is below
`iphone charger` (0.261), so no single `min_sem` makes all three off-catalog queries
`no_results` while keeping all 20 eval queries out of `no_results`. Leaving `dynabolt` aside,
the next eval query is `elcb` at 0.331, a gap of 0.070 above `iphone charger`.

**Chosen: `min_sem = 0.30`** (roughly the middle of 0.261 to 0.331).
- All three off-catalog queries become `no_results`.
- `dynabolt` also becomes `no_results`. The ranker does not find its product anyway: the best
  hit is P-0017 (a cable gland) and P-0007 is not in the top 5, because "dynabolt" is a trade
  name that appears nowhere in the catalog text. Saying "nothing found" is more honest than
  offering five unrelated products. No rule was added for this query.
- The other 19 eval queries are unaffected.

**Limits.** The gap rests on three off-catalog queries and is only 0.07 wide, so it is a
rough threshold, not a proven boundary. The rule also cannot fire whenever any query token is a
substring of some name or code: keyword matching is substring-based, so short words match
inside longer ones ("can" in "lubricant"), and an off-catalog query containing such a word
gets `kw > 0` and goes to `needs_clarification` instead.
