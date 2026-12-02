TO FILL after the live run: model used and demo date. Not yet run against a real model; all numbers are offline.

## a. How your scoring formula works — the weights and thresholds you chose, why, and the trade-off you accepted. When would auto-select go wrong?

`score = (0.5·sem + 0.5·kw + 0.2·exact + 0.1·both) / 1.3`: `kw` is the share of query tokens inside the normalised name + code, `sem` cosine similarity (all-MiniLM-L6-v2) with name + category + description, `exact` whether the query equals the code, `both` whether `sem` and `kw` both exceed 0.3. Auto-select needs a score of 0.55 and a lead of 0.10; `kw = 0` with `sem < 0.30` (`min_sem`) is no results; otherwise it asks with the top 5.

I gave meaning and words equal weight (0.5 each), so that neither signal can win alone and both get the same say. In an early test, words alone found 10 of 20, meaning alone 16, and the two together 17, so the balance worked better than either extreme. I did not test other splits, so I can't claim 0.5 is the best one.

The floor (0.55) and the margin (0.10) were my starting values. I kept them, because I used my one tuning change on the exact-match rule instead. Looking at the results afterwards, they behave sensibly: meaning alone or words alone can reach only 0.385, below the floor, so neither is enough by itself; the one exception is an exact product code, which reaches 0.538 and is meant to be nearly enough alone; and the margin sits between the near-ties the agent asked about (leads of 0.02 to 0.04) and the picks it made correctly (leads of 0.13 and more). They also have a weak spot: "TORQMAX" is asked about by only 0.001, and "torq max" is picked wrongly.

The trade-off is asking over guessing, deliberately: a wrong item in a purchase shortlist is worse than an extra question. Of the 20 eval queries, 7 are auto-selected (all correct), 1 finds nothing and 12 are asked, each with the expected product among the choices.

**When auto-select goes wrong.** When a wrong product matches on both words and meaning, or its code, and leads by 0.10. Outside the eval, `torq max` selects P-0042, an empty brand listing "TORQMAX", not the torque wrench P-0043 (code `TORQMAX`). Both match every word through substrings; the stub's meaning wins: 0.649 to 0.424 overall.

Other failures are misses or wrong questions, not wrong selections: the eval's `dynabolt` and `disposable hand protection`, off-catalog queries with a short word inside names (`a pizza` asks, angle grinder first), and codes typed without dashes (`FSTHBM12X50` finds nothing: no separator tolerance).

## b. What you verified about CatalogService before building on it, and how. If you found something wrong with it, say what, and how you found it.

I read the code, ran queries, scanned all 63 rows; each finding is pinned by a test (`docs/service-audit.md`). Wrong:
- `search()` ignores `category`: "cable" returns the same rows (all 13 hits at `limit=50`) with "Fasteners" or a nonexistent category; legacy paging mishandles unaligned offsets and repeats the last page past the end. Read the code; ran queries.
- Returned rows are the service's own dicts: mutating one changes later results. Ran a mutation.
- `search_async` blocks the event loop. Read the code.
- In the data (scanned): P-0061 alone exceeds 2,000 characters; `Electrical` and `Electricals` as two categories; codes equal except for case (P-0030, P-0031); near-duplicate breakers P-0023 and P-0024 whose codes differ only by en dashes; P-0055's name and code swapped (name `WD-40/400ML`).

## c. Your eval numbers — before and after, with the failing query names.

The raw row calls the starter `CatalogService.search`; the hybrid rows call `HybridSearch`, the code `search_products` wraps, not the agent. Top-1 is the best-ranked hit even where the tool would ask.

| run | top-1 | auto-selected right/wrong | asked | no results |
|---|---|---|---|---|
| raw `CatalogService` | 10/20 | n/a | n/a | n/a |
| hybrid, untuned | 17/20 | 5/1 | 13 | 1 |
| hybrid, tuned | 17/20 | 7/0 | 12 | 1 |

Top-1 failures (what came first):
- **raw:** `armoured cable 6mm` (P-0013), `TORQMAX` (P-0042), `hard hat with vents` (P-0016), `rust loosener can` (P-0061), `disposable hand protection` (P-0029), `spike arrestor for switchboard` (P-0002); nothing for `wd40`, `elcb`, `fluorescent worker jacket`, `dynabolt`.
- **untuned and tuned:** `TORQMAX` (P-0042; untuned selected it, tuned asks), `disposable hand protection` (P-0029; asks), `dynabolt` (P-0017; no results).

The one change: `exact` counts only when the query equals the code, no longer when it is a substring of name + code (that double-counted `kw`). A prediction written before the tuned run said top-1 would not move and three decisions would: `FST-HB-M12X50` and `CBL-PVC-25` from asking to the correct selection, `TORQMAX` from a wrong selection to asking. Those three moved, and nothing else.

Limits: the change was chosen and judged on the same 20 queries, so it is not evidence of generalisation; `min_sem` rests on three off-catalog queries; the backend was chosen on these 20 in the early test from (a), whose script is not in the repo (TF-IDF + keyword reached 13/20; `docs/eval-notes.md`).

## d. What stops the agent calling add_to_shortlist with a product_id it invented rather than one that search actually returned? If nothing stops it, say so.

Only part of it. `add_to_shortlist` checks only that each id exists: one not in the catalog gets `unknown_id` and never reaches state.

Nothing stops a real id that no search returned: there is no provenance check. The prompt allows ids from tool results or the user's message and forbids made-up ones, but only as advice. Closing it means rejecting ids that no search returned and the user did not type, in `get_product_details` too.

TO FILL after the live run: whether the model sent any id in the demos that no search had returned.

## e. One thing you would improve with more time.

Recognise that a word matching one product's name and another's code is ambiguous, and always ask then. That ambiguity caused the one known wrong auto-select (`torq max`) and nearly a second (`TORQMAX`).

Alternatives: checking added ids against this conversation's searches; typo and separator tolerance, letting a fuzzy match join the choices but never auto-select alone.

## Other choices worth knowing

- `selected_product` is last-write-wins for parallel searches; an extra field, `pending`, keeps quantities during clarifications.
- Fitting 2,000 characters cuts descriptions first, then other long strings, then trailing list items, never the five choices: each keeps id, code, name, price, currency and unit.
