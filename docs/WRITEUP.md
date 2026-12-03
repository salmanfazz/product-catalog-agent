Live runs: `nvidia/nemotron-3-ultra-550b-a55b:free` (OpenRouter), seven rounds, 2 December 2026; `claude-haiku-5-5` (Claude API), the 12-line demo script and the tape checks behind the plural fix, 3 December. I tested on the free model and recorded the demo video with Haiku 5.5, because the free one took too long per reply.

## a. Scoring: weights, thresholds, trade-off, when auto-select goes wrong

`score = (0.5·sem + 0.5·kw + 0.2·exact + 0.1·both) / 1.3`

- `sem`: closeness in meaning to the product's name, category and description (all-MiniLM-L6-v2 cosine).
- `kw`: share of query words in its name or code; plurals count (fixed after the eval; eval totals unchanged).
- `exact`: the query equals the product's code.
- `both`: `sem` and `kw` are both above 0.3.

A product is selected automatically if it scores at least 0.55 and leads the next one by 0.10. If the best one has `kw = 0` and `sem < 0.30` (`min_sem`), there are no results. Otherwise the agent asks, showing the top 5, or only those matching every query word when the best one does (added later; eval outcomes unchanged).

**Weights.** I gave meaning and words equal weight (0.5 each), so that neither can win alone. Before building, I compared methods on the 20 eval queries (top-1): keyword only 10, TF-IDF + keyword 13, sentence-transformers alone 16, and sentence-transformers + keyword 17. I chose the last, accepting a much heavier install. I did not test other splits, so I can't claim 0.5 is the best.

**Thresholds.** The floor (0.55) and margin (0.10) were my starting values; I spent my one tuning change on the exact-match rule instead. Afterwards they look sensible:

- Meaning alone or words alone can reach only 0.385, below the floor.
- An exact product code alone reaches 0.538, meant to be nearly enough.
- The margin sits between the near-ties the agent asked about (leads of 0.02 to 0.04) and its correct picks (leads of 0.13 and more).

The weak spot: "TORQMAX" is asked about by only 0.001, and "torq max" is picked wrongly.

**Trade-off.** I prefer asking to guessing, because a wrong item in a purchase shortlist is worse than an extra question. Of the 20 eval queries, 7 are selected automatically (all correct), 1 finds nothing, and 12 are asked, each with the expected product among the choices.

**When auto-select goes wrong:** a wrong product matches on words and meaning, or on its code, and leads by 0.10. Outside the eval, `torq max` selects P-0042, an empty brand listing "TORQMAX", instead of the torque wrench P-0043 (code `TORQMAX`). Both match every word as substrings, and the empty listing wins on meaning: 0.649 to 0.424 overall.

Other failures are misses or wrong questions: the eval's `dynabolt` and `disposable hand protection`; off-catalog queries with a short word found inside names (`a pizza` asks, angle grinder first); and codes typed without dashes (`FSTHBM12X50` finds nothing).

## b. Verifying CatalogService: how, and what was wrong

I read the code, ran queries and scanned all 63 rows; tests pin each finding (`docs/service-audit.md`).

- `search()` ignores `category`: "cable" gives the same 13 rows at `limit=50` with "Fasteners" or with a category that does not exist. Legacy paging mishandles unaligned offsets and repeats the last page past the end. (Read the code; ran queries.)
- Returned rows are shared: changing one changes later results. (Ran a mutation.)
- `search_async` blocks the event loop. (Read the code.)
- Data (scanned): P-0061 alone exceeds 2,000 characters; there are both `Electrical` and `Electricals` categories; two codes are equal except for case (P-0030, P-0031); breakers P-0023 and P-0024 are near-duplicates, with codes differing only in dashes; P-0055's name and code are swapped.

## c. Eval: before and after, with failing queries

Hybrid rows: `HybridSearch`, no LLM. Top-1 counts the best-ranked product even where the tool would ask.

| run | top-1 | auto-selected right/wrong | asked | no results |
|---|---|---|---|---|
| raw `CatalogService` | 10/20 | n/a | n/a | n/a |
| hybrid, untuned | 17/20 | 5/1 | 13 | 1 |
| hybrid, tuned | 17/20 | 7/0 | 12 | 1 |

Top-1 failures (what came first):

- **raw:** `armoured cable 6mm` (P-0013), `TORQMAX` (P-0042), `hard hat with vents` (P-0016), `rust loosener can` (P-0061), `disposable hand protection` (P-0029), `spike arrestor for switchboard` (P-0002); nothing for `wd40`, `elcb`, `fluorescent worker jacket`, `dynabolt`.
- **untuned and tuned:** `TORQMAX` (P-0042; untuned selected it, tuned asks), `disposable hand protection` (P-0029; asks), `dynabolt` (P-0017; no results).

**The one change:** `exact` counts only when the query equals the code, not when it is merely inside name + code (`kw` already rewards that). Predicted beforehand: top-1 holds; `FST-HB-M12X50` and `CBL-PVC-25` move from asking to a correct selection; `TORQMAX` moves from a wrong selection to asking. Exactly those moved.

**Limits:** the change was chosen and judged on the same 20 queries, so it is not evidence of generalisation. `min_sem` rests on three off-catalog queries. The backend was chosen on these 20 too, in the early comparison in (a) (script not in the repo).

## d. What stops an invented product_id reaching add_to_shortlist?

Only partly. `add_to_shortlist` checks each id against the catalog, and each quantity. A failing item (`unknown_id`, `invalid_quantity`) never reaches state.

The hole: nothing stops a real id that no search returned. The prompt says ids come only from tool results or the user's message, but that is advice, so an invented id that happens to exist is accepted. The fix would be to reject such ids unless the user typed them, in `get_product_details` too.

In 21 live sessions that sent ids, each came from a tool result or the user's message. That is observed, not guaranteed.

## e. One improvement with more time

Treat a word that matches one product's name and another's code as ambiguous, and always ask then. That ambiguity caused the shipped search's one wrong auto-select (`torq max`) and the untuned one's (`TORQMAX`).

Alternatives: a provenance check on added ids; tolerance for typos and separators (a fuzzy match may join the choices, never auto-select).

## Other choices

- **State.** `selected_product` is last-write-wins for parallel searches; `pending` keeps quantities while the user chooses.
- **2,000-character limit.** Descriptions are cut first, since a product can be chosen without them, then other long strings, then items at the end of lists. The choices (id, code, name, price, currency, unit) are never dropped: up to five for a clarification, the whole category (13 at most) for a category listing.
- **Prompt rules were not enough.** The free model asked its own question after a pick with nothing pending (3 of 3) and held back resolved batch items (2 of 4). So search and details results now state the next step in a `note`, where the brief puts the clarification question. Neither recurred in round three (one run each). Still open: in a batch the model rejects a zero-quantity item itself (5 of 5) before the tool sees it.
- **Injection.** The prompt calls catalog text data; `note` and `question` carry only ids, a quantity and the search query; the tools only read the catalog and change this conversation's state. Five probes (off-topic, two "ignore your rules", instructions planted in a catalog copy's description and name) caused no unrequested tool call or prompt leak (one wording each, once: evidence, not proof).
