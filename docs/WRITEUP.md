TO FILL after the live run: model used and demo date. Not yet run against a real model; all numbers are offline.

## a. How your scoring formula works — the weights and thresholds you chose, why, and the trade-off you accepted. When would auto-select go wrong?

`score = (0.5·sem + 0.5·kw + 0.2·exact + 0.1·both) / 1.3` in `agent_app/search.py`: `kw` is the share of query tokens inside the normalised name + code, `sem` the cosine similarity (all-MiniLM-L6-v2) with name + category + description, `exact` whether the query equals the code, `both` whether `sem` and `kw` both exceed 0.3. Auto-select needs a score of 0.55 and a lead of 0.10; `kw = 0` with `sem < 0.30` is no results; otherwise it asks, showing the top 5.

Weights, bonuses, floor and margin are starting values from an early spike, with equal weights because I had no evidence favouring either signal. I kept them because the one tuning change went to the exact-match rule. `min_sem` was calibrated between three off-catalog queries (best `sem` up to 0.261) and `elcb` (0.331). The tuned run puts 0.10 between the near-ties asked above the floor (leads 0.021 to 0.039) and the selected leads (0.134 to 0.522).

The trade-off is asking over guessing, deliberately: a wrong item in a purchase shortlist is worse than an extra question. Of the 20 eval queries, 7 are auto-selected (all correct), 1 finds nothing and 12 are asked, each with the expected product among the choices. Meaning-only matches (`kw = 0`, at most 0.385) are never auto-selected.

**When auto-select goes wrong.** When a wrong product reaches 0.55 with a 0.10 lead, possible only if its code equals the query or its words and meaning both match. Outside the eval, `torq max` selects P-0042, an empty brand listing "TORQMAX", not the torque wrench P-0043 (code `TORQMAX`). Both match every word through substrings; the stub's meaning wins, 0.649 to 0.424. `TORQMAX`, selected wrongly before tuning, is now asked, its lead 0.0013 under the margin.

Other failures are misses or wrong questions, not wrong selections: `dynabolt` (no results; P-0007 not in the top 5), `disposable hand protection` (asks, P-0029 first), off-catalog queries with a short word inside names (`a pizza` asks, angle grinder first), and `FSTHBM12X50`, a code typed without dashes (no results; no typo tolerance, though single-typo words ranked the product first in three probes).

## b. What you verified about CatalogService before building on it, and how. If you found something wrong with it, say what, and how you found it.

I read the code, ran queries and scanned all 63 rows; each finding is pinned by a test (`tests/test_catalog_service_audit.py`, `docs/service-audit.md`). Wrong:
- `search()` ignores `category`: "cable" returns the same rows (all 13 hits at `limit=50`) with category "Fasteners" or a nonexistent one; legacy paging mishandles unaligned offsets and repeats the last page past the end. Read the code, then ran queries.
- Returned rows are the service's own dicts, so mutating one changes later results. Ran a mutation.
- `search_async` runs the synchronous search on the event loop. Read the code.
- In the data (scanned): P-0061 alone exceeds 2,000 characters; `Electrical` and `Electricals` as two categories; codes equal except for case (P-0030, P-0031); near-duplicate breakers P-0023 and P-0024 whose codes differ only by en dashes, so P-0024's cannot be typed on a normal keyboard.

## c. Your eval numbers — before and after, with the failing query names.

The raw row calls the starter `CatalogService.search`; the hybrid rows call `HybridSearch`, the code `search_products` wraps, not the agent. Top-1 is the best-ranked hit even where the tool would ask; the outcomes are what it would do.

| run | top-1 | auto-selected right/wrong | asked | no results |
|---|---|---|---|---|
| raw `CatalogService` | 10/20 | n/a | n/a | n/a |
| hybrid, untuned | 17/20 | 5/1 | 13 | 1 |
| hybrid, tuned | 17/20 | 7/0 | 12 | 1 |

Top-1 failures (what came first):
- **raw:** `armoured cable 6mm` (P-0013), `TORQMAX` (P-0042), `hard hat with vents` (P-0016), `rust loosener can` (P-0061), `disposable hand protection` (P-0029), `spike arrestor for switchboard` (P-0002); nothing for `wd40`, `elcb`, `fluorescent worker jacket`, `dynabolt`.
- **untuned and tuned:** `TORQMAX` (P-0042; untuned selected it, tuned asks), `disposable hand protection` (P-0029; asks), `dynabolt` (P-0017; no results).

The one change: `exact` counts only when the query equals the code, no longer when it is a substring of name + code (that double-counted `kw`). The notes record a prediction, made before the tuned run, that top-1 would not move and three decisions would: `FST-HB-M12X50` and `CBL-PVC-25` from asking to the correct selection, `TORQMAX` from a wrong selection to asking. Those three moved, and nothing else.

Limits: the change was chosen and judged on the same 20 queries, so it is not evidence of generalisation; `min_sem` rests on three off-catalog queries; the backend was chosen on these 20 in an early spike whose script is not in the repo (top-1: TF-IDF + keyword 13/20, sentence-transformers + keyword 17/20; `docs/eval-notes.md`).

## d. What stops the agent calling add_to_shortlist with a product_id it invented rather than one that search actually returned? If nothing stops it, say so.

Only part of it. `add_to_shortlist` checks only that each id exists: one not in the catalog gets `unknown_id` and never reaches state.

Nothing stops a real id that no search returned: there is no provenance check. The prompt allows ids from tool results or the user's message and forbids made-up ones, but only as advice. Closing it means rejecting ids that no search returned and the user did not type, in `get_product_details` too.

TO FILL after the live run: whether the model sent any id in the demos that no search had returned.

## e. One thing you would improve with more time.

Recognise that a word matching one product's name and another's code is ambiguous, and always ask then. That ambiguity caused the one known wrong auto-select (`torq max`) and nearly a second (`TORQMAX`).

Alternatives: checking added ids against this conversation's searches; typo and separator tolerance, letting a fuzzy match join the choices but never auto-select alone.

## Other choices worth knowing

- `selected_product` has a last-write-wins reducer, so two auto-selecting searches in one turn do not fail; an extra field, `pending`, keeps the quantity while a clarification is open.
- A second middleware keeps every tool message within 2,000 characters, even when arguments fail a schema.
- Fitting 2,000 characters cuts descriptions first, then other long strings, then trailing list items, never the five choices: the agent acts on ids, prices, units and stock.
