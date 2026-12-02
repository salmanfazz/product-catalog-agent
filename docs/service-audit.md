# CatalogService audit

Scope: `catalog/service.py` and `data/products.json` as shipped (neither file was edited).
All tests are in `tests/test_catalog_service_audit.py` and pin current behaviour, so a passing test means the fault is real.
Run: `.venv/bin/pytest tests/test_catalog_service_audit.py -v` (26 passed).

"Found by" is one of: read the code, ran a query, scanned the data.

## Service defects

- **`category` is ignored by `search()`.** The method builds a filtered `rows` list, logs its length, then searches `self._index.lookup(query)` over the whole catalog. `search("cable", category="Fasteners", limit=50)` and `search("cable", category="No Such Category", limit=50)` both return the same 13 rows as `search("cable", limit=50)`; at the default `limit=10` all three return the same first 10. Test: `test_category_filter_is_ignored`. Found by: read the code, confirmed by running queries.
- **`page_mode="legacy"` drops unaligned offsets.** The page is `offset // limit`, so with 5 "bolt" hits and `limit=3`, `offset=1` and `offset=2` both return page 0 (`P-0001, P-0002, P-0003`), the same as `offset=0`. Aligned offsets (0, 3) match strict mode. Tests: `test_legacy_paging_drops_unaligned_offset`, `test_legacy_paging_aligned_offsets_match_strict`. Found by: read the code, confirmed by running queries.
- **`page_mode="legacy"` repeats the last page past the end.** The page index is clamped to the last page, so `offset=1000` returns `P-0007, P-0009` instead of `[]`; strict mode returns `[]`. Inference, not tested: a caller that pages until it gets an empty page would never stop. Test: `test_legacy_paging_past_end_repeats_last_page`. Found by: read the code, confirmed by running queries.
- **Rows are shared mutable references.** `get_product`, `all_products` (a shallow list copy) and `search` return the very dict objects the service holds. Changing `get_product("P-0001")["price"]` changes what every later call returns. A fresh `CatalogService()` re-reads the file and is unaffected. Test: `test_rows_are_shared_references` (restores the value). Found by: read the code, confirmed by running a mutation.
- **`search_async` is a blocking wrapper.** It is `await asyncio.sleep(0)` followed by a direct synchronous `self.search(...)`. No thread or executor, so the search runs on the event loop. Test: `test_search_async_is_blocking_wrapper` (checks the source with `inspect.getsource`; it does not time the call). Found by: read the code.
- **Unknown id raises `ProductNotFound`, a `KeyError` subclass.** `str(exc)` is `"'P-9999'"` (quoted, from `KeyError.__str__`) and the exception carries only the id, no message. Lookup is exact and case sensitive (`p-0001` is not found). Test: `test_get_product_unknown_raises`. Found by: ran a query.

## Data findings

- **One row is far larger than the rest.** `P-0061` (Gate Valve 50mm) serialises to 3808 characters (`json.dumps`) because its description is 3635 characters; no other row is over 400. Test: `test_one_row_exceeds_2000_chars`. Found by: scanned the data.
- **Null price on two rows:** `P-0053` and `0090012`. Test: `test_null_price_ids`. Found by: scanned the data.
- **Null stock on one row:** `P-0008`. `P-0028` has stock `0` (out of stock, a different state from unknown). Tests: `test_null_stock_ids`, `test_zero_stock_is_distinct_from_null_stock`. Found by: scanned the data.
- **Two ids do not follow the `P-NNNN` pattern:** `0090012` (Copper Busbar 100A) and `0090013` (Weatherproof Enclosure IP65). Both have "Legacy catalogue row" descriptions, code prefix `LGC-`, and are the last two rows in the file. Test: `test_nonstandard_ids_exist`. Found by: scanned the data.
- **`TORQMAX` is both a stub and a real product.** `P-0042` has name `TORQMAX`, code `HT-TQW-BRAND`, description "Brand listing carried over from the legacy catalogue. No specification recorded." `P-0043` has code `TORQMAX` and name "Torque Wrench 1/2 inch Drive 40-210Nm". Both are 265.0 MYR with stock 40. `search("torqmax")` returns both, stub first. Test: `test_torqmax_is_stub_vs_real`. Found by: scanned the data, confirmed by running a query.
- **P-0055 has its name and code swapped.** Its name is `WD-40/400ML` (code-like) and its code is `Multi Purpose Lubricant Spray` (the product's name); it is the only code with a space inside it. The agent's search still finds it (`WD-40` selects it), since its keyword match covers name and code together, but anything that shows the name shows a code. Test: `test_p0055_name_and_code_are_swapped`. Found by: scanned the data.
- **"10 categories" includes `Electrical` and `Electricals`.** These are one trade category spelt two ways: `Electrical` has `P-0030..P-0033` and `0090012`; `Electricals` has `P-0034..P-0036` and `0090013`. `list_categories()` returns 10 strings, but a filter on either one misses the other's rows. (This was not listed in the brief.) Tests: `test_ten_categories`, `test_electrical_and_electricals_are_distinct_categories`. Found by: scanned the data.
- **Codes that collide when case is ignored.** `P-0030` has code `SW-2G-13A` and `P-0031` has `sw-2g-13a` (a different product: metal clad, 19.8 vs 14.5 MYR). Exact-match uniqueness holds, so `test_ids_and_codes_unique` passes, but a case-insensitive code lookup is ambiguous. Test: `test_codes_colliding_when_case_folded`. Found by: scanned the data.
- **Two rows share the display name `Cable Gland PG16`.** `P-0017` (nylon, code `CBL-GLD-PG16`, 1.30) and `P-0018` (brass, code `CBL-GLD-PG16-BR`, 1.55). The name alone does not identify the product. Test: `test_duplicate_display_name`. Found by: scanned the data.
- **Code oddities.** `P-0011` code is `"CBL-PVC-25 "` (trailing space). `P-0024` code is `MCB–63A–C` with en dashes (U+2013) instead of hyphens; it is the only non-ASCII code. Test: `test_code_whitespace_and_non_ascii_oddities`. Found by: scanned the data.
- **Two near-duplicate 63A breakers, and only one code can be typed.** `P-0023` ("MCB 63A", code `MCB-63A-C`, 28.0 MYR) and `P-0024` ("MCB 63A Curve C", code `MCB–63A–C`, 31.5 MYR) are both single pole 63 amp 6kA miniature circuit breakers, and their codes differ only in the dash characters. Only `P-0024`'s name and description say "C curve"; `P-0023` carries the C only in its code. Typed on a normal keyboard, `P-0024`'s code is exactly `P-0023`'s code, so `search("MCB-63A-C")` ranks `P-0023` first (correctly, for that string) and only the en-dash spelling ranks `P-0024` first. A user who types `P-0024`'s code by hand gets the other breaker ranked first by `CatalogService.search`. (The agent's own search maps unicode dashes to hyphens before comparing, so it treats both spellings alike: `normalise` in `agent_app/search.py`.) Test: `test_near_duplicate_mcbs_only_one_code_is_typeable`. Found by: scanned the data, confirmed by running queries.
- **P-0061's description has a trailing space** (the only other string with stray whitespace, besides `P-0011`'s code). Test: `test_code_whitespace_and_non_ascii_oddities`.

## Checked and found clean

Scanned the data and pinned by test; no defect found.

- 63 rows, every row has exactly the nine fields of the starter kit README (`docs/STARTER_README.md`) in the same order (`test_all_rows_have_exactly_the_readme_fields`).
- Ids and codes are unique as exact strings (`test_ids_and_codes_unique`).
- `price` is a float or null and `stock` an int or null; none negative, no booleans, no non-numbers (`test_price_and_stock_types_and_signs`). Price range 0.05 to 620.0.
- Currency is `MYR` on every row. `uom` values are `PCS` (47), `MTR` (9), `SET` (3), `BOX` (2), `PRS` (1), `ROL` (1), all within the starter README's set (`test_currency_and_uom_sets`).
- Strict paging is a plain `rows[offset:offset+limit]` slice for every limit from 1 to 10 and every offset from 0 to 7 (the query "bolt" has 5 hits), and `limit=0` returns `[]` (`test_strict_paging_is_plain_slice`).

## Not tested

- Whether the unfiltered search ranking is good. That is a ranking-quality question, answered by the eval (`docs/eval-notes.md`), not by this audit.
- Negative `offset` and negative `limit` were probed once by hand (strict mode returned `[]` for `offset=-1, limit=3` and for `limit=-1`; legacy returned a page for `offset=-5`) but are not pinned by tests.
