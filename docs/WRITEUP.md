Live runs: `nvidia/nemotron-3-ultra-550b-a55b:free` (OpenRouter), three rounds, 2 December 2026; `demos/` holds the last, on the final code.

## a. The scoring formula: weights, thresholds, trade-off, and when auto-select goes wrong

`score = (0.5·sem + 0.5·kw + 0.2·exact + 0.1·both) / 1.3`: `kw` is the share of query tokens inside the normalised name + code, `sem` cosine similarity (all-MiniLM-L6-v2) with name + category + description, `exact` whether the query equals the code, `both` whether `sem` and `kw` both exceed 0.3. Auto-select needs a score of 0.55 and a lead of 0.10; `kw = 0` with `sem < 0.30` (`min_sem`) is no results; otherwise it asks with the top 5.

I gave meaning and words equal weight (0.5 each), so that neither signal can win alone and both get the same say. In an early test, words alone found 10 of 20, meaning alone 16, and the two together 17, so the balance worked better than either extreme. I did not test other splits, so I can't claim 0.5 is the best one.

The floor (0.55) and the margin (0.10) were my starting values. I kept them, because I used my one tuning change on the exact-match rule instead. Looking at the results afterwards, they behave sensibly: meaning alone or words alone can reach only 0.385, below the floor, so neither is enough by itself; the one exception is an exact product code, which reaches 0.538 and is meant to be nearly enough alone; and the margin sits between the near-ties the agent asked about (leads of 0.02 to 0.04) and the picks it made correctly (leads of 0.13 and more). They also have a weak spot: "TORQMAX" is asked about by only 0.001, and "torq max" is picked wrongly.

The trade-off is asking over guessing, deliberately: a wrong item in a purchase shortlist is worse than an extra question. Of the 20 eval queries, 7 are auto-selected (all correct), 1 finds nothing and 12 are asked, each with the expected product among the choices.

**When auto-select goes wrong.** When a wrong product matches on both words and meaning, or its code, and leads by 0.10. Outside the eval, `torq max` selects P-0042, an empty brand listing "TORQMAX", not the torque wrench P-0043 (code `TORQMAX`). Both match every word through substrings; the stub's meaning wins: 0.649 to 0.424 overall.

Other failures are misses or wrong questions, not wrong selections: the eval's `dynabolt` and `disposable hand protection`, off-catalog queries with a short word inside names (`a pizza` asks, angle grinder first), and codes typed without dashes (`FSTHBM12X50` finds nothing: no separator tolerance).

## b. What I verified about CatalogService, how, and what was wrong

I read the code, ran queries, scanned all 63 rows; each finding is pinned by a test (`docs/service-audit.md`). Wrong:
- `search()` ignores `category` ("cable" gives the same 13 rows at `limit=50` with "Fasteners" or a nonexistent category); legacy paging mishandles unaligned offsets and repeats the last page past the end. Read the code; ran queries.
- Returned rows are the service's own dicts: mutating one changes later results. Ran a mutation.
- `search_async` blocks the event loop. Read the code.
- Data (scanned): P-0061 alone exceeds 2,000 characters; categories `Electrical` and `Electricals`; codes equal but for case (P-0030, P-0031); near-duplicate breakers P-0023 and P-0024, codes differing only in dashes; P-0055's name and code swapped.

## c. Eval numbers: before and after, with failing query names

Hybrid rows run `HybridSearch`, which `search_products` wraps, with no agent or LLM. Top-1 is the best-ranked hit, even where the tool would ask.

| run | top-1 | auto-selected right/wrong | asked | no results |
|---|---|---|---|---|
| raw `CatalogService` | 10/20 | n/a | n/a | n/a |
| hybrid, untuned | 17/20 | 5/1 | 13 | 1 |
| hybrid, tuned | 17/20 | 7/0 | 12 | 1 |

Top-1 failures (what came first):
- **raw:** `armoured cable 6mm` (P-0013), `TORQMAX` (P-0042), `hard hat with vents` (P-0016), `rust loosener can` (P-0061), `disposable hand protection` (P-0029), `spike arrestor for switchboard` (P-0002); nothing for `wd40`, `elcb`, `fluorescent worker jacket`, `dynabolt`.
- **untuned and tuned:** `TORQMAX` (P-0042; untuned selected it, tuned asks), `disposable hand protection` (P-0029; asks), `dynabolt` (P-0017; no results).

The one change: `exact` counts only when the query equals the code, not when it is inside name + code (which double-counted `kw`). Predicted before the tuned run: top-1 holds; `FST-HB-M12X50` and `CBL-PVC-25` move from asking to correct selection, `TORQMAX` from wrong selection to asking. Exactly those moved.

Limits: the change was chosen and judged on the same 20 queries, so it is not evidence of generalisation; `min_sem` rests on three off-catalog queries; the backend was chosen on these 20 too, in (a)'s early test (script not in the repo; TF-IDF + keyword: 13/20; `docs/eval-notes.md`).

## d. What stops add_to_shortlist taking a product_id the agent invented?

Only part of it. `add_to_shortlist` checks each id against the catalog and each quantity; an item failing either (`unknown_id`, `invalid_quantity`) never reaches state.

Nothing stops a real id that no search returned: there is no provenance check. The prompt limits ids to tool results and the user's message, but only as advice, so an invented id that exists would be accepted. The fix: reject ids no search returned and the user did not type, in `get_product_details` too.

Observed, not guaranteed: in the 19 live sessions where the model sent ids, each came from a tool result or the user's message.

## e. One thing I would improve with more time

Recognise that a word matching one product's name and another's code is ambiguous, and always ask then. That ambiguity caused the one known wrong auto-select (`torq max`) and nearly a second (`TORQMAX`).

Alternatives: checking added ids against this conversation's searches; typo and separator tolerance, letting a fuzzy match join the choices but never auto-select alone.

## Other choices worth knowing

- `selected_product` is last-write-wins for parallel searches; `pending` keeps quantities during clarifications.
- Fitting 2,000 characters cuts descriptions, then other long strings, then trailing list items; never the five choices, each with id, code, name, price, currency and unit.
- Live-run lesson: the free model ignored prompt rules, asking its own question after a pick with no quantity pending (3 of 3) and holding resolved batch items back (2 of 4). So search and details results now state the next step in a `note`, where the brief puts the clarification question; in the final round neither recurred (one run of each). Still open: in a batch the model rejects a zero-quantity item itself (5 of 5) instead of sending it to the tool.
