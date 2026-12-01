The agent has not yet been run against a real model; every number here is from offline runs.

TO FILL after the live run: the model used (`LLM_MODEL`) and the demo date.

## a. How your scoring formula works — the weights and thresholds you chose, why, and the trade-off you accepted. When would auto-select go wrong?

`score = (0.5·sem + 0.5·kw + 0.2·exact + 0.1·both) / 1.3` (`agent_app/search.py`). `kw` is the share of query tokens found inside the normalised name + code; `sem` the cosine similarity (all-MiniLM-L6-v2) with name + category + description; `exact` means the query equals the code; `both` means `sem` and `kw` both exceed 0.3. Auto-select needs a score of at least 0.55 and a lead of 0.10 over the second; `kw = 0` with `sem < 0.30` means no results; otherwise the top 5 go back as a question.

The weights came from a throwaway spike; afterwards I changed only `exact`. Without an exact code, the floor is reachable only when `sem` and `kw` both exceed 0.3, so both signals must agree; a purely semantic match tops out at 0.385. `min_sem` sits between three off-catalog queries (best `sem` up to 0.261) and `elcb` (0.331).

The trade-off is asking over guessing: on the 20 eval queries it auto-selects 7 (all correct) and asks on 12, including every query found only by meaning, such as `wd40`.

It goes wrong when:
- **A stub shares the query's text.** P-0042, a brand listing named "TORQMAX", outranks the real wrench P-0043 (code `TORQMAX`) on `sem`, 0.512 against 0.055. It was auto-selected before tuning; now it leads by 0.0987 against the 0.10 margin and is clarified. That is luck: a slightly different embedding would select it again.
- **A trade name is absent from the catalog.** `dynabolt` gets `sem` 0.247, below the off-catalog `iphone charger` (0.261), and returns no results.
- **A keyword matches by coincidence.** Matching is by substring ("can" is inside "lubricant"), so an off-catalog query with such a word is asked about instead of reported as not found; `disposable hand protection` ranks a surge protection device first.
## b. What you verified about CatalogService before building on it, and how. If you found something wrong with it, say what, and how you found it.

I read the code, ran queries and scanned all 63 rows, pinning each finding in a test that passes only while the fault exists (`tests/test_catalog_service_audit.py`, `docs/service-audit.md`). Wrong:
- `search()` ignores `category`: "cable" returns the same 13 rows with category "Fasteners" or a nonexistent one. Read the code, then ran queries.
- Legacy paging returns the wrong page for unaligned offsets and repeats the last page past the end. Same method.
- Returned rows are the service's own dicts, so mutating one changes later results. Ran a mutation.
- `search_async` runs the synchronous search on the event loop. Read the code.
- In the data (scanned): P-0061 alone exceeds 2,000 characters; `Electrical` and `Electricals` as two categories; codes equal except for case (P-0030, P-0031); near-duplicate breakers P-0023 and P-0024 whose codes differ only by en dashes, so P-0024's cannot be typed on a normal keyboard.
- Clean: all nine documented fields on every row, unique ids, no negative prices or stock.

## c. Your eval numbers — before and after, with the failing query names.

The eval calls `HybridSearch`, the code `search_products` wraps, not the agent. Top-1 is the best-ranked hit even where the tool would ask; the outcomes are what it would do.

| run | top-1 | top-5 | auto-selected right/wrong | asked | no results |
|---|---|---|---|---|---|
| raw `CatalogService` | 10/20 | 12/20 | n/a | n/a | n/a |
| hybrid, untuned | 17/20 | 19/20 | 5/1 | 13 | 1 |
| hybrid, tuned | 17/20 | 19/20 | 7/0 | 12 | 1 |

Top-1 failures (what came first):
- **raw:** `armoured cable 6mm` (P-0013), `TORQMAX` (P-0042), `hard hat with vents` (P-0016), `rust loosener can` (P-0061), `disposable hand protection` (P-0029), `spike arrestor for switchboard` (P-0002); nothing for `wd40`, `elcb`, `fluorescent worker jacket`, `dynabolt`.
- **untuned and tuned:** `TORQMAX` (P-0042; untuned selected it, tuned asks), `disposable hand protection` (P-0029; asks), `dynabolt` (P-0017; no results).

The one change: `exact` counts only when the query equals the code, no longer when it is a substring of name + code (that double-counted `kw`). As the notes predicted before the run, top-1 did not move; `FST-HB-M12X50` and `CBL-PVC-25` went from asking to the correct selection, `TORQMAX` from a wrong selection to asking.

Limits: the change was chosen and judged on the same 20 queries, so it is not evidence of generalisation; `min_sem` rests on three off-catalog queries; the backend was chosen on these 20 in a spike not in the repo (top-1: TF-IDF + keyword 13/20, sentence-transformers + keyword 17/20).

## d. What stops the agent calling add_to_shortlist with a product_id it invented rather than one that search actually returned? If nothing stops it, say so.

Only part of it. `add_to_shortlist` looks every id up in the catalog: an id that does not exist gets a per-item `unknown_id` status and never reaches state.

Nothing stops a real id that no search returned, including a plausible wrong one (P-0002 for P-0001): there is no provenance check. The system prompt's "Product ids come only from tool results in this conversation" is advice, not enforcement. Closing it means recording every id `search_products` returned and rejecting the rest, in `get_product_details` too, since it accepts any id and sets `selected_product`.

TO FILL after the live run: whether the model sent any id in the demos that no search had returned.

## e. One thing you would improve with more time.

A held-out set of 50 or more queries, with verbatim product names, partial codes and off-catalog queries: every threshold, the backend and the change were chosen on the same 20 queries plus three off-catalog ones, so I cannot tell whether any further fix helps.

Alternatives: handling placeholder rows like P-0042; the provenance check from (d).

## Other choices worth knowing

- `selected_product` has a last-write-wins reducer, so two auto-selecting searches in one turn do not fail; an extra state field, `pending`, remembers the quantity while a clarification is open.
- A second middleware wraps tool calls, so every tool message stays within 2,000 characters even when arguments fail a schema.
- To fit 2,000 characters, descriptions are cut first, then other long strings, then trailing list items (never the five choices): the agent acts on ids, prices, units and stock.
