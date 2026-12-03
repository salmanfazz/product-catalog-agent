# Eval notes

## What the eval measures, and its limits

- **What is called.** `eval/run_eval.py` calls `HybridSearch.rank` and `HybridSearch.decide`
  (`agent_app/search.py`). That is the ranking and decision code the `search_products` tool
  wraps. No agent and no LLM are involved. The `raw` run calls the starter kit's
  `CatalogService.search` with its default arguments.
- **Two different measures.**
  - "Top-1" means the best-ranked hit, even where the tool would ask a clarification
    question instead of picking it. "Top-5" means the expected product is among the first
    five.
  - The five outcome counts say what the agent would actually have done:
    - `auto_correct`: selected the right product;
    - `auto_wrong`: selected a wrong product;
    - `clarified_expected_in_top5`: asked, with the right product among the choices;
    - `clarified_expected_missing`: asked, without it;
    - `no_results`: reported nothing found.
- **The change is judged on the same 20 queries it was chosen with.** I picked it after
  reading the untuned per-query results; TORQMAX and the two prefix-code queries are what made
  me look at `exact`. So the tuned numbers are **not evidence that it generalises**. The
  reasons it should help on unseen queries are argued below, but this eval does not test them.
- **`min_sem` (0.30) was calibrated on only three off-catalog queries** (section below).
- **The sentence-transformers backend was itself chosen using these 20 queries** (the spike
  measured it on them; see "Backend choice" below). So even the untuned run is not an unbiased
  estimate.
- **Reproducibility.**
  - Every config is written out in `eval/run_eval.py`, so changing the `SearchConfig`
    defaults does not change any run.
  - No LLM and no API key, and no environment variable to set. `SentenceTransformerEmbedder`
    loads all-MiniLM-L6-v2 from the Hugging Face cache when it is there, without contacting
    the Hub, and downloads it once when it is not.
  - Re-running all three configs gave byte-identical JSON (scores rounded to 3 decimals, keys
    sorted, no timestamps).
  - Another machine or torch build could still move an embedding in the third decimal, which
    matters for TORQMAX (below).

```
.venv/bin/python eval/run_eval.py --config raw      # -> eval/results/raw.json
.venv/bin/python eval/run_eval.py --config untuned  # -> eval/results/untuned.json
.venv/bin/python eval/run_eval.py --config tuned    # -> eval/results/tuned.json
```

## Results

| run | top-1 | top-5 | auto_correct | auto_wrong | clarified_expected_in_top5 | clarified_expected_missing | no_results |
|---|---|---|---|---|---|---|---|
| raw (`CatalogService.search`) | 10/20 | 12/20 | n/a | n/a | n/a | n/a | n/a |
| untuned (before the tuning change) | 17/20 | 19/20 | 5 | 1 | 13 | 0 | 1 |
| tuned (untuned + `exact_code_only`) | 17/20 | 19/20 | 7 | 0 | 12 | 0 | 1 |

`raw` makes no decisions, so it has no outcome counts.

**raw: top-1 failures (10)**, query → what came first instead (none = no results at all):
- `armoured cable 6mm` → P-0013 (P-0022 is 2nd)
- `TORQMAX` → P-0042 (P-0043 is 2nd)
- `wd40` → none
- `elcb` → none
- `hard hat with vents` → P-0016
- `rust loosener can` → P-0061 (its only hit)
- `disposable hand protection` → P-0029 (its only hit)
- `fluorescent worker jacket` → none
- `spike arrestor for switchboard` → P-0002
- `dynabolt` → none

The expected product is also missing from raw's top 5 for 8 of these: all except
`armoured cable 6mm` and `TORQMAX`.

**untuned: top-1 failures (3):**
- `TORQMAX` → P-0042 (P-0043 is 2nd). This is also the one wrong auto-selection: P-0042 is
  **selected** (`auto_wrong`).
- `disposable hand protection` → P-0029 (P-0050 is 2nd; the query is clarified with P-0050
  among the choices).
- `dynabolt` → P-0017 (P-0007 is not in the top 5; the decision is `no_results`).

All three are also raw failures. untuned fixes seven raw failures (`armoured cable 6mm`, `wd40`,
`elcb`, `hard hat with vents`, `rust loosener can`, `fluorescent worker jacket`,
`spike arrestor for switchboard`) and adds no new failure.

**tuned: top-1 failures (3)**, the same three queries with the same wrong products:
- `TORQMAX` → P-0042
- `disposable hand protection` → P-0029
- `dynabolt` → P-0017

The difference is in the decisions: TORQMAX is now clarified instead of auto-selected (see below).

**What changed between untuned and tuned** (every query whose rank, score, status or outcome moved):

| query | rank | status | outcome |
|---|---|---|---|
| `FST-HB-M12X50` | unchanged (P-0001 first); P-0002 0.744 → 0.590 | needs_clarification → **selected** P-0001 | clarified_expected_in_top5 → **auto_correct** |
| `CBL-PVC-25` | P-0011 still first; P-0012 0.642 → 0.489, 2nd → 3rd (P-0059 now 2nd) | needs_clarification → **selected** P-0011 | clarified_expected_in_top5 → **auto_correct** |
| `TORQMAX` | unchanged (P-0042 first, now 0.658 instead of 0.812; P-0043 0.560 2nd) | selected → **needs_clarification** | auto_wrong → **clarified_expected_in_top5** |

The other 17 queries have identical top-5 ids, scores, status and outcome in `untuned.json`
and `tuned.json`.

## Backend choice (early spike, not in the repo)

Before the build, a throwaway spike compared search backends on the 20 eval queries, all with
the same untuned formula. The spike script is not included, so these numbers cannot be
reproduced from the repo.

| variant | top-1 | top-5 |
|---|---|---|
| baseline `CatalogService` | 10/20 | 12/20 |
| keyword only | 10/20 | 14/20 |
| TF-IDF only | 12/20 | 18/20 |
| TF-IDF + keyword | 13/20 | 18/20 |
| sentence-transformers only | 16/20 | 16/20 |
| sentence-transformers + keyword | 17/20 | 19/20 |

Sentence-transformers + keyword was chosen, at the cost of a heavier install (PyTorch and the
~90 MB all-MiniLM-L6-v2 model).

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
| hard hat with vents | P-0049 | P-0049 | 0.517 | 0.25 | no ("vents" counts as "vent", in "Vented") |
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
0.247 (`dynabolt`) to 0.430. The two groups overlap: `dynabolt` (0.247) is below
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
gets `kw > 0` and goes to `needs_clarification` instead (for example `a pizza`: "a" is inside
most names, so it asks with an angle grinder first).

## The one tuning change: prediction (written after the raw and untuned runs, before the tuned run)

Inputs: `eval/results/raw.json` (top-1 10/20, top-5 12/20) and `eval/results/untuned.json`
(top-1 17/20, top-5 19/20; outcomes auto_correct 5, auto_wrong 1, clarified_expected_in_top5 13,
clarified_expected_missing 0, no_results 1). Nothing besides these two configs had been run
against the real embedding model when this section was written.

**The change.** `exact` counts only when the normalised query equals the product's normalised
code. A query that is merely a substring of name + code no longer earns `exact_bonus`.
(Config field `exact_code_only=True`; everything else as in `untuned`.)

**Why, independent of these 20 queries.**
- If the query is a substring of name + code, every query token is too, so `kw` is already
  1.0. The substring branch of `exact` therefore adds a second reward for the same evidence.
- That branch is not discriminating. "bolt" is "exact" for every bolt, a brand name is "exact"
  for every product carrying it, and a code is "exact" for every longer code it prefixes.
- A whole-code match is the one case where the user has typed this product's identifier,
  which is the evidence the bonus was meant to reward.

**Metric it targets.** Mainly `outcomes`: decisions on code-like queries. It changes scores,
so it can move rank too, and I predict top-1 and top-5 stay the same.

**Which queries can move.** In `untuned.json` only three queries have any `exact` hit:
`FST-HB-M12X50`, `CBL-PVC-25` and `TORQMAX`. Any `exact` hit has kw 1 and score >= 0.538, so it
would have appeared in the top 5. No other query has one, so no other query can move.
Predicted scores below are the untuned values minus `0.2 / 1.3 = 0.154` for each hit that loses
`exact`, worked out by hand from the untuned run.

| query | untuned | predicted tuned |
|---|---|---|
| `FST-HB-M12X50` | P-0001 0.774 vs P-0002 0.744 (both exact): needs_clarification | P-0002 drops to 0.590 (its code is `FST-HB-M12X50-HD`); lead 0.185 -> **selected P-0001, auto_correct** |
| `CBL-PVC-25` | P-0011 0.650 vs P-0012 0.642 (both exact): needs_clarification | P-0012 drops to 0.489 (code `CBL-PVC-25-TE`), below P-0059 0.498; lead 0.152 -> **selected P-0011, auto_correct** |
| `TORQMAX` | P-0042 0.812 vs P-0043 0.560 (both exact): **selected P-0042, auto_wrong** | P-0042 (name "TORQMAX", code `HT-TQW-BRAND`) drops to 0.658; P-0043 (code `TORQMAX`) keeps 0.560; lead 0.0987 against margin 0.10 -> needs_clarification, clarified_expected_in_top5. Top-1 stays P-0042 (wrong). |

**Predicted totals.** top-1 17/20 and top-5 19/20 (unchanged). Outcomes: auto_correct 7,
auto_wrong 0, clarified_expected_in_top5 12, clarified_expected_missing 0, no_results 1.

**What could be wrong or get worse.**
- **TORQMAX is a knife edge.** The predicted lead (0.0987) is only 0.0013 under the margin. Any
  difference in the embedding (another machine, another torch build) could leave it
  `auto_wrong`. If it does clarify, that is luck of the numbers, not a design that handles the
  stub. The stub still ranks first because its name *is* the query (sem 0.512 against the
  wrench's 0.055) and it still gets `both_bonus`.
- **Verbatim product names lose the bonus.** A user who types a product's full name exactly
  ("Hex Bolt M12 x 50mm") used to get +0.154 and now does not. With kw 1 the score is
  `(0.5*sem + 0.5 + 0.1*both) / 1.3`, and the both-bonus needs sem > 0.30. So reaching the
  floor 0.55 now needs sem > 0.30, where before it needed only sem >= 0.03 (and the margin
  still applies on top). Some such queries will go from selected to needs_clarification.
  None of the 20 queries is a verbatim name, so **this eval cannot show that cost**.
- **Partial codes lose the bonus for every match equally.** For example, "CBL-PVC" no longer
  gives `exact` to the whole CBL-PVC family. Order within the family does not change, but the
  scores are lower. That pushes the family toward clarification, which seems right for a
  partial code.
- **Duplicate codes still both get the bonus.** P-0030 and P-0031 share the code `SW-2G-13A`, so a
  query for that code still gives both `exact`. Their scores stay within 0.01 of each other
  (measured later: 0.768 and 0.759 under both configs), and the query is clarified, both before
  and after.

**Considered on paper, not run.**
- **Raise `margin` until TORQMAX clarifies.** Its lead is 0.252, so the margin would have to
  be fitted to that one row. It would also clarify `18 watt led panel` (lead 0.145) and
  `mcb 63 amp c curve` (0.134).
- **Raise `both_threshold` above the stub's sem 0.512.** The stub would still lead by about
  0.17 and still be selected.
- **Lower `w_sem`.** Both TORQMAX hits have kw 1, so the stub wins for any `w_sem > 0`.
- **"Clarify when more than one hit is exact".** This sends TORQMAX to clarification more
  robustly. But it keeps every exact code that prefixes another code in clarification for
  good, and moves nothing else. I preferred fixing what `exact` means.

## The tuned run: what happened (written after its one run)

`tuned` was run once. Every prediction above held:
- The three predicted queries moved as predicted, to the third decimal: P-0002 0.590,
  P-0012 0.489 (now 3rd behind P-0059 0.498), and P-0042 0.658 against P-0043 0.560.
- No other query moved.
- Totals: top-1 17/20 and top-5 19/20, both unchanged. Outcomes went from 5 / 1 / 13 / 0 / 1 to
  7 / 0 / 12 / 0 / 1.

**What got worse.** Nothing among the 20 queries. That is only partly reassuring:
- The one cost I expected (verbatim product-name queries losing the bonus) is a kind of query
  this eval does not contain.
- The TORQMAX improvement is the knife edge predicted above: a lead of 0.0987 against a margin
  of 0.10.

**What did not improve.**
- Top-1 is the same, with the same three failures.
- The change is a decision improvement (one wrong auto-selection removed, two correct ones
  added), not a ranking improvement.

For the one tuning change, no other value or rule was tried against the real embedding model.
The full list of runs with it:
- **`raw`** (no model), three times. All three gave identical files.
- **`untuned`**, three times:
  - the first run;
  - a re-run with `HF_HUB_OFFLINE=1` after adding the config field, which showed the field
    changed nothing but its own key in the JSON;
  - a determinism re-run.
- **A one-off `rank` of `TORQMAX`, `FST-HB-M12X50` and `CBL-PVC-25` with the untuned config**,
  to read unrounded scores for the prediction.
- **`tuned`**, twice: its one run, and a determinism re-run after the defaults changed, which
  gave a byte-identical file.
- **The slow test suite** (`pytest -m slow`), several times, all after the single `tuned` run
  and the defaults flip. It calls `decide` with the shipped (tuned) config on the 20 eval
  queries and the three off-catalog queries, as a pass/fail check, and (added later) pins the
  known failures in the last section. It changed nothing.
- **Read-only probes after the eval**, with `decide` and the shipped config unless noted:
  queries outside the 20 such as `torq max`, `torqmax wrench`, `FSTHBM12X50`, the typo
  queries and `a pizza`, and `SW-2G-13A` under both configs. Nothing was tuned on them.
- **On 3 December, for the two later changes** (the last two sections): `tuned` after the change
  to the clarification choices, with the same printed results; `untuned` and `tuned` twice each
  after the plural fix, which moved one query's scores (`hard hat with vents`); the full test
  suite, slow tests included; and more read-only search probes.

## Shipped config

`SearchConfig()` defaults = **tuned**: `w_sem 0.5, w_kw 0.5, exact_bonus 0.2, both_bonus 0.1,
both_threshold 0.3, floor 0.55, margin 0.10, min_sem 0.30, top_k 5, exact_code_only True`.
`tests/test_search.py::test_shipped_defaults_are_the_tuned_config` pins this.

Why tuned rather than untuned:
- It has a reason that does not depend on these queries: the old substring branch of `exact`
  double-counted `kw` and rewarded substring coincidences.
- On the 20 it removed the only confident wrong answer and turned two clarifications on exact
  codes into correct selections, with no query getting worse.

Accepted costs:
- A user who types a product's full name exactly gets less help from the score than before.
- TORQMAX's clarification is fragile.

`untuned` remains reproducible with `exact_code_only=False`.

## Three queries the shipped agent handles in a known way

**TORQMAX** (expected P-0043, the torque wrench whose *code* is `TORQMAX`).
- **Why the stub wins.** P-0042 is a legacy brand listing: its *name* is "TORQMAX" and its
  description says "No specification recorded".
  - The query embeds close to a product whose name is the query (sem 0.512), and far from the
    wrench's description (sem 0.055).
  - Both products have kw 1.
  - The stub's sem clears `both_threshold`, so it also gets `both_bonus`.
  - Under the untuned rule both were `exact`, so the stub led by 0.252 and was auto-selected.
- **Shipped behaviour.** Only P-0043 is `exact`, which closes the lead to 0.0987. That is just
  under the 0.10 margin, so `decide` returns `needs_clarification` with P-0042 first and P-0043
  second, the only two choices. The agent asks instead of answering wrongly.
- **Honest caveat.** This is by 0.0013 of margin, not by design. The stub still ranks first.
  - With both products at kw 1, the lead is `(0.5 * (sem_stub - sem_wrench) - 0.1) / 1.3`.
  - That reaches the 0.10 margin when the sem gap reaches 0.46. The observed gap is 0.457
    (0.512 - 0.055).
  - So a shift of about 0.003 in the gap, from another model build or a different description
    for either product, would make it `auto_wrong` again. A robust fix would need to
  recognise placeholder rows, which is a catalog-data rule, not a scoring one. It was not
  attempted, because it would be a second change.

**`FST-HB-M12X50` and `CBL-PVC-25`** (exact codes that are prefixes of other codes:
`FST-HB-M12X50-HD`, `CBL-PVC-25-TE`).
- **untuned:** both clarified (leads 0.031 and 0.008).
- **Shipped:** both **selected**, the correct product (leads 0.185 and 0.152).

**`dynabolt`** (expected P-0007, an anchor bolt).
- "Dynabolt" is a trade name that appears nowhere in the catalog text, so kw is 0 for every
  product.
- The best sem is 0.247 (P-0017, a cable gland), below `min_sem` 0.30, so the shipped agent
  reports **no results**.
- The ranking is wrong anyway: P-0007 is not in the top 5. The change cannot affect a kw-0
  query, and the slow test still lists `dynabolt` as the known collision with the off-catalog
  queries.

## Known search failures outside the eval set

Found after the eval, with the shipped config and the real embedding model; none of these is among the 20
queries, and nothing was changed for them.

- **`torq max` (with a space) auto-selects the wrong product: P-0042, the empty brand stub,**
  instead of the torque wrench P-0043.
  - `torq` and `max` are both substrings of "TORQMAX", the stub's name and the wrench's code, so
    both products get kw 1. Neither gets `exact`, since the query is no product's code.
  - The stub's sem is higher (0.487 against 0.101), so it scores 0.649 against 0.424: a lead of
    0.225, well over the 0.10 margin.
  - `TORQMAX` itself is clarified (lead 0.0987, above), and `torqmax wrench` ranks P-0043 first
    (measured on this machine: selected, 0.642 against the stub's 0.503, lead 0.139).
- **A code typed without its dashes finds nothing.** `FSTHBM12X50` (P-0001's code) returns
  `no_results`: it matches no keyword, and its best sem is 0.283 (P-0001), under `min_sem` 0.30.
  `FST-HB-M12X50` and `fst-hb-m12x50` select P-0001. There is no tolerance for typos or missing
  separators.
- **Single typos in ordinary words did better**, through the semantic score: in the three tried,
  the right product ranks first. Measured on this machine, `tape mesure 5m` selects P-0041
  (Measuring Tape 5m, 0.579) and `led panle 18w` selects P-0032 (LED Panel Light 18W, 0.565),
  both just over the 0.55 floor, and `angle grindr` asks with P-0045 (Angle Grinder 4 inch) first.

These are pinned as known results, not as desired behaviour, by slow tests. They pin
statuses only for `torq max` (selected, far over the margin), the dashed codes (selected, lead
0.185) and `FSTHBM12X50` (no results, though only 0.017 under `min_sem`; the test's comment gives
the measured sem); for `torqmax wrench` and the typo queries they pin only the product ranked
first. The tests are
`test_known_wrong_auto_select_torq_max`, `test_known_miss_code_typed_without_dashes` and
`test_single_typos_in_ordinary_words_still_rank_the_product_first` in `tests/test_search.py`.

## After the eval: which hits a clarification offers (3 December 2026)

Asking for "pvc cable" or "torqmax" filled the five choices with unrelated products. Now, when
the best hit has every query word in its name or code (plurals allowed), a clarification offers
only the hits that do; if it is the only one, it and those within the margin of its score. It can
be a single choice, mostly for a lone word such as "gate". When the best hit lacks a word ("do you
have pvc cable", "wd40"), the list is still the top five.

This is not a scoring change: weights, thresholds, ranking and statuses are as before, and the
`--config tuned` eval printed the same results before and after.

## After the eval: plurals count in the keyword score (3 December 2026)

A live run asked "which one did you mean?" for "measuring tapes" with a single choice: "tapes"
did not match "Measuring Tape 5m", so the score was 0.514, under the floor. The singular scored
0.735 and was selected. Now a token longer than three letters that ends in "s" also counts when
its singular occurs, in `kw` as it already did for the clarification choices.

This is a change to the scoring, made after the eval and apart from the one tuning change; I treat
it as a bug fix. Weights and thresholds are as before. Both `untuned` and `tuned` were re-run:
top-1, top-5, outcome counts and failing queries are the same. The one eval query it moved is
`hard hat with vents` (`kw` 0 to 0.25, best score 0.199 to 0.295, still asks). The calibration
table above shows the new values. It does not handle other plural forms ("boxes").

