TO FILL after the live run: model used and demo date. Not yet run against a real model; all numbers are offline.

## a. How your scoring formula works — the weights and thresholds you chose, why, and the trade-off you accepted. When would auto-select go wrong?

`score = (0.5·sem + 0.5·kw + 0.2·exact + 0.1·both) / 1.3` (`agent_app/search.py`): `kw` is the share of query tokens inside the normalised name + code, `sem` the cosine similarity (all-MiniLM-L6-v2) with name + category + description, `exact` whether the query equals the code, `both` whether `sem` and `kw` both exceed 0.3. Auto-select needs a score of 0.55 and a 0.10 lead over the second; `kw = 0` with `sem < 0.30` is no results; otherwise it asks, showing the top 5.

Weights, bonuses, floor and margin are starting values from an early spike and the plan, with equal weights because I had no evidence favouring either signal. I kept them because the one tuning change went to the exact-match rule. `min_sem` was calibrated between three off-catalog queries (best `sem` up to 0.261) and `elcb` (0.331). Afterwards, the tuned run shows 0.10 falling between the near-ties clarified above the floor (leads 0.021 to 0.039) and the selected leads (0.134 to 0.522), with TORQMAX (0.098) at the edge.

The trade-off is asking over guessing: 7 of the 20 eval queries are auto-selected (all correct) and 12 asked, including every match found only by meaning (`kw = 0` tops out at 0.385).

**When auto-select goes wrong.** It picks a wrong product only when that product scores 0.55 and leads by 0.10, which needs its code to equal the query, or its words and meaning both to match (`kw` and `sem` above 0.3). TORQMAX is the case in the data: the stub P-0042, a brand listing named "TORQMAX" (`sem` 0.512 against 0.055), outranks the real wrench P-0043, whose code is `TORQMAX`. It was auto-selected before tuning. Now its lead of 0.0987 is just under the margin, so it is clarified, but the stub still ranks first and a slightly different embedding would select it again.

Other failures are misses or wrong questions, not wrong selections: `dynabolt` (`no_results`; P-0007 not in the top 5), `disposable hand protection` (asks, P-0029 before P-0050), and, from the code, an off-catalog query containing "can" (inside "lubricant"), asked about instead of reported as not found.

## b. What you verified about CatalogService before building on it, and how. If you found something wrong with it, say what, and how you found it.

I read the code, ran queries and scanned all 63 rows; each finding is pinned by a test (`tests/test_catalog_service_audit.py`, `docs/service-audit.md`). Wrong:
- `search()` ignores `category`: "cable" returns the same 13 rows with category "Fasteners" or a nonexistent one; legacy paging returns the wrong page for unaligned offsets and repeats the last page past the end. Read the code, then ran queries.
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

Only part of it. `add_to_shortlist` looks each id up: one not in the catalog gets a per-item `unknown_id` status and never reaches state.

Nothing stops a real id that no search returned: there is no provenance check. The system prompt's rule that ids come only from tool results is advice, not enforcement. Closing it means recording every id `search_products` returned and rejecting the rest, in `get_product_details` too, since it accepts any id and sets `selected_product`.

TO FILL after the live run: whether the model sent any id in the demos that no search had returned.

## e. One thing you would improve with more time.

A held-out set of 50 or more queries, with verbatim product names, partial codes and off-catalog queries. The backend, `min_sem` and the one change all rest on the 20 eval and three off-catalog queries, so I cannot tell whether a further fix helps.

Alternatives: handling placeholder rows like P-0042; the provenance check from (d).

## Other choices worth knowing

- `selected_product` has a last-write-wins reducer, so two auto-selecting searches in one turn do not fail; an extra field, `pending`, keeps the quantity while a clarification is open.
- A second middleware keeps every tool message within 2,000 characters, even when arguments fail a schema.
- Fitting 2,000 characters cuts descriptions first, then other long strings, then trailing list items, never the five choices: the agent acts on ids, prices, units and stock.
