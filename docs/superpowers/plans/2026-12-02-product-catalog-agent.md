# Product Catalog Research Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the SuDu AI pre-task: a LangChain agent over a 63-product catalog with hybrid search, a custom shortlist reducer, batch adds, a terminal loop, a Streamlit UI, an eval, demos and a write-up.

**Architecture:** `agent_app/` holds one module per concern: `services.py` (safe catalog wrapper, 2,000-char fitting), `search.py` (keyword + sentence-transformers hybrid ranking and the select/clarify decision), `state.py` (state schema and reducers), `tools.py` (the four tools), `middleware.py`, `agent.py`, `config.py`, `cli.py`. Search and eval run offline with an injectable embedder; only the agent needs an LLM (OpenRouter free model via env vars). `app.py` (Streamlit) is a thin layer over the same agent.

**Tech Stack:** Python 3.12, `langchain==1.0.4`, `langgraph==1.0.3`, `langchain-openai` (version resolved in Task 1), `sentence-transformers` (`all-MiniLM-L6-v2`), numpy, streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-product-catalog-agent-design.md`

## Global Constraints

- `langchain==1.0.4`, `langgraph==1.0.3`; use `create_agent` from `langchain.agents`; never `create_react_agent` from `langgraph.prebuilt`.
- Required: system prompt, the four tools `search_products` / `get_product_details` / `add_to_shortlist` / `get_shortlist`, a custom reducer, at least one middleware wrapping the model call, at least one genuinely async tool, `InjectedState` where a tool reads state, tools return `Dict[str, Any]` or a LangGraph `Command`.
- Every tool result must fit in 2,000 characters (`MAX_TOOL_CHARS = 2000`).
- `search_products` returns scored results with a confidence (brief's tool table): one high-confidence match auto-selects and updates state; several below threshold return the top 5 with `status: "needs_clarification"`; no match returns a friendly message with alternatives. The tool owns the clarification question; the agent adds none.
- `AgentState` keeps `messages`, `selected_product`, `shortlist` (reducer `add_shortlist_items`: append, sum quantities by id, replace signal); at most one extra field (`pending`).
- Do not edit `data/products.json` or `catalog/service.py`.
- Bonus: batch operations only. Partial failure: add resolved items now, per-item status, ask only about the rest.
- Secrets: API key only in `.env` (gitignored); commit `.env.example`.
- Git commits carry no AI trailer (user instruction).

## Review Focus

Likely to bite a real user, none required by the spec. Each has a pinned test in the owning task.
1. A shortlisted product with `price: null` (P-0053, `0090012`) must not break the total. Expect "price unavailable" and a total over priced items only. (Task 7)
2. Quantity edge cases: `0`, `-3`, `2.5`, `"5"`, `True`, `10**9`. Expect a per-item invalid-quantity status, never a crash or a silent coercion. (Task 7)
3. Empty, whitespace or very long search query. Expect `no_results` with a friendly message, not an exception. (Task 4)
4. The only over-cap row (P-0061, ~3,800 chars) must come back trimmed within 2,000 chars, from every tool. (Tasks 3, 7)
5. LLM errors (missing key, rate limit, network) in the terminal loop and UI. Expect a one-line friendly message and a usable session. (Tasks 9, 12)

---

### Task 1: Environment, scripted model and wiring smoke test

**Files:**
- Create: `.env.example`, `pytest.ini`, `tests/scripted_model.py`, `tests/test_imports.py`, `tests/test_wiring_smoke.py`
- Modify: `requirements.txt`

**Interfaces:** Produces: a working `.venv` (gitignored); the confirmed import paths for `create_agent`, `wrap_model_call`/`ModelRequest`, `AgentState`, `InjectedState`, `InjectedToolCallId`, `Command`, `ChatOpenAI`; and `tests/scripted_model.ScriptedChatModel(replies: list[AIMessage])`, a `BaseChatModel` that replays the replies, records every message list it receives in `.seen`, and whose `bind_tools` returns itself. Later tasks use the paths this task proves, not guesses. **Decision:** the CLI and Streamlit drive the agent with `ainvoke` (an async-only tool cannot run under sync `.invoke()`).

- [ ] **Step 1: Write failing test** `test_imports.py::test_pinned_versions_and_core_imports`: `importlib.metadata.version("langchain") == "1.0.4"`, `version("langgraph") == "1.0.3"`, and every symbol above imports.
- [ ] **Step 2: Create `.venv`, install, run the test** (`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`). Expected first: FAIL; fix import paths until PASS. Record the proven paths in a comment at the top of the test.
- [ ] **Step 3: Write failing smoke test** `test_wiring_smoke.py` (scripted model, toy tools, no catalog): `test_custom_state_schema_with_reducer_field` (a `state_schema` extending `AgentState` with an `Annotated` reducer field merges two updates); `test_async_tool_returning_command_updates_state` (via `ainvoke`); `test_wrap_model_call_edits_system_message_under_ainvoke` (`ScriptedChatModel.seen` shows the edit); `test_checkpointer_roundtrips_replace_signal` (an in-memory checkpointer carries a `Replace`-style update across two turns on one `thread_id`).
- [ ] **Step 4: Run it; make each pass.** If the dataclass `Replace` does not survive the checkpointer, switch the replace signal to a plain dict `{"__replace__": [items]}` and note the change at the top of Task 6 before continuing. If middleware does not run under `ainvoke`, stop and report.
- [ ] **Step 5: Resolve `langchain-openai`** to a version compatible with `langchain==1.0.4`; pin it and the other direct deps (`sentence-transformers`, `numpy`, `streamlit`, `pytest`, `python-dotenv`, `pytest-asyncio`) in `requirements.txt`. Define marker `slow` in `pytest.ini`.
- [ ] **Step 6: Write `.env.example`** with `LLM_API_KEY=`, `LLM_MODEL=`, `LLM_BASE_URL=https://openrouter.ai/api/v1`.
- [ ] **Step 7: Commit** `chore: pin dependencies and smoke-test wiring`.

### Task 2: Prove what is wrong with `CatalogService`

**Files:** Create `tests/test_catalog_service_audit.py`, `docs/service-audit.md`.

**Interfaces:** Consumes `catalog.CatalogService` read-only. Produces: `docs/service-audit.md`, the raw material for write-up (b).

- [ ] **Step 1: Write characterization tests** (each asserts the actual, faulty behaviour):
  - `test_category_filter_is_ignored`: `search("cable")` equals `search("cable", category="Fasteners")`.
  - `test_legacy_paging_drops_unaligned_offset`: with `page_mode="legacy"`, `search("bolt", limit=3, offset=2)` equals `offset=0`.
  - `test_legacy_paging_past_end_repeats_last_page`: offset far beyond results returns the last page, not `[]`.
  - `test_rows_are_shared_references`: mutating `get_product("P-0001")["price"]` changes `get_product` afterwards.
  - `test_search_async_is_blocking_wrapper`: `inspect.getsource` shows `asyncio.sleep(0)` then a sync call.
  - Data facts: `test_one_row_exceeds_2000_chars` (P-0061), `test_null_price_ids == {"P-0053","0090012"}`, `test_null_stock_ids == {"P-0008"}`, `test_nonstandard_ids_exist` (`0090013`), `test_torqmax_is_stub_vs_real` (P-0042 name `TORQMAX`, P-0043 code `TORQMAX`).
- [ ] **Step 2: Run an exploratory pass over all 63 rows** against the README schema, and turn each answer into an invariant test in the same file: `test_ten_categories` (`list_categories()` has 10), `test_ids_and_codes_unique`, `test_price_and_stock_types_and_signs` (number or null, never negative), `test_currency_and_uom_sets` (record the actual sets; `uom` ⊆ `PCS, MTR, BOX, SET, ROL, PRS`), `test_strict_paging_is_plain_slice`, `test_get_product_unknown_raises`. Any surprise (duplicate code, odd currency, negative price) becomes a finding. `Catalog.in_category` and the shortlist totals in later tasks depend on these answers.
- [ ] **Step 3: Run** `.venv/bin/pytest tests/test_catalog_service_audit.py -v`. Expected: all PASS (they pin current behaviour). Any that FAIL means a finding in the spec was wrong: fix the test and note it.
- [ ] **Step 4: Write `docs/service-audit.md`**: one bullet per finding, what the test shows, and how it was found.
- [ ] **Step 5: Commit** `test: characterise CatalogService defects`.

### Task 3: Safe catalog wrapper and 2,000-char fitting

**Files:** Modify `agent_app/services.py`; Test `tests/test_services.py`.

**Interfaces:** Produces:
```python
MAX_TOOL_CHARS = 2000
class Catalog:
    def __init__(self, service: CatalogService | None = None) -> None
    def get(self, product_id: str) -> dict          # a copy; raises catalog.ProductNotFound
    def all(self) -> list[dict]                      # copies
    def categories(self) -> list[str]
    def in_category(self, category: str) -> list[dict]   # exact match on row["category"]
def compact_row(row: dict, max_description: int = 200) -> dict   # keeps id, code, name, category, price, currency, uom, stock; truncates description with "..."
def choice_row(row: dict) -> dict                                  # slim: id, code, name, price, uom only (used for clarification choices)
def fit(result: dict, max_chars: int = MAX_TOOL_CHARS) -> dict    # json.dumps(result) <= max_chars; never drops below 5 "choices"; shrinks text fields (descriptions first, then the longest string); sets "truncated": True when it cut anything
```

- [ ] **Step 1: Write failing tests:** `test_get_returns_copy` (mutating result leaves catalog intact); `test_get_unknown_raises`; `test_in_category_actually_filters` (all rows have the category; count differs from `all()`); `test_compact_row_truncates_long_description` (P-0061 compact ≤ 600 chars); `test_fit_keeps_small_result_unchanged`; `test_fit_shrinks_oversized_result_under_cap` (P-0061 full row, `len(json.dumps(out)) <= 2000`, `out["truncated"] is True`); `test_fit_never_returns_over_cap_for_any_row` (loop all 63); `test_five_choices_fit_on_worst_case` (the 5 longest-named rows as `choice_row`s plus status and question, under 2,000 chars, still 5 choices).
- [ ] **Step 2: Run** them. Expected: FAIL (not defined).
- [ ] **Step 3: Implement** the signatures above. `Catalog.get` deep-copies. `fit` re-checks length after each shrink pass.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat: catalog wrapper and result fitting`.

### Task 4: Hybrid search and the select/clarify decision

**Files:** Create `agent_app/search.py`; Test `tests/test_search.py`, `tests/conftest.py`.

**Interfaces:** Consumes `Catalog` (Task 3). Produces:
```python
class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray      # L2-normalised rows
class SentenceTransformerEmbedder:                         # all-MiniLM-L6-v2, lazy-loaded
@dataclass(frozen=True)
class SearchConfig:
    w_sem: float = 0.5; w_kw: float = 0.5; exact_bonus: float = 0.2; both_bonus: float = 0.1
    both_threshold: float = 0.3; floor: float = 0.55; margin: float = 0.10; min_sem: float = 0.25; top_k: int = 5
@dataclass(frozen=True)
class Hit: id: str; score: float; sem: float; kw: float; exact: bool
@dataclass(frozen=True)
class Decision: status: Literal["selected","needs_clarification","no_results"]; hits: list[Hit]
class HybridSearch:
    def __init__(self, catalog: Catalog, config: SearchConfig = SearchConfig(), embedder: Embedder | None = None) -> None
    def rank(self, query: str, category: str | None = None, limit: int = 5) -> list[Hit]
    def decide(self, query: str, category: str | None = None) -> Decision
```
Scoring (from the spike): keyword = fraction of query tokens that are substrings of `name + code` (lowercased); exact = normalised query equals normalised code or is a substring of normalised `name + code`; semantic = cosine over `name + category + description`, clipped at 0; merged = (`w_sem*sem + w_kw*kw + exact_bonus*exact + both_bonus*[sem>t and kw>t]`) divided by `(w_sem + w_kw + exact_bonus + both_bonus)` so scores are 0..1. `decide`: `selected` iff top ≥ `floor` and top − second ≥ `margin` (a single hit counts as margin = top); `no_results` iff the query has no alphanumeric characters, or the best hit has `kw == 0` and `sem < min_sem` (dense cosine is rarely near zero, so this floor must be calibrated, not guessed); else `needs_clarification`. `floor`/`margin`/`min_sem` defaults above are placeholders: Task 5 sets the final values and records why. (Outcome, recorded in `docs/eval-notes.md`: `min_sem` calibrated to 0.30 in Task 4; Task 5's one tuning change made `exact` mean "normalised query equals normalised code" only, shipped as `SearchConfig.exact_code_only = True`.)

- [ ] **Step 1: Write `conftest.py`** with `FakeEmbedder` (hashed bag-of-words vectors, deterministic, no download) and a `search` fixture over the real catalog.
- [ ] **Step 2: Write failing tests:** `test_exact_code_ranks_first` ("FST-HB-M12X50" → P-0001 top hit, `exact` True); `test_category_filter_applies`; `test_scores_between_0_and_1`; `test_unique_confident_match_is_selected`; `test_near_tie_needs_clarification` (inject a fake embedder + config so two hits tie within `margin`); `test_garbage_query_is_no_results` (`""`, `"   "`, `"!!!"`, 5,000-char string → `no_results`, no exception; Review Focus 3); `test_decision_hits_capped_at_top_k`.
- [ ] **Step 3: Write slow tests** (`@pytest.mark.slow`, real embedder): `test_real_model_loads_and_ranks` ("fluorescent worker jacket" has P-0052 in top 5) and `test_out_of_catalog_queries_are_no_results` ("pizza", "iphone charger", "banana bread recipe" → `no_results`, while all 20 eval queries are not). Print each query's best `sem` and use the gap to set `min_sem`; record the values in `docs/eval-notes.md` (Task 5).
- [ ] **Step 4: Run** fast tests: expected FAIL, then implement, then PASS (`pytest -m "not slow"`). Run the slow test once and confirm PASS.
- [ ] **Step 5: Commit** `feat: hybrid search with select/clarify decision`.

### Task 5: Eval harness, three runs, and the one tuning change

**Files:** Create `agent_app/evaluation.py`, `eval/run_eval.py`, `tests/test_evaluation.py`, `eval/results/` (outputs), `docs/eval-notes.md`.

**Interfaces:** Consumes `HybridSearch.rank`, `CatalogService.search`, `eval/queries.json`. Produces:
```python
@dataclass(frozen=True)
class Failure: query: str; expected: str; got: str | None
@dataclass(frozen=True)
class EvalResult:
    top1: int; top5: int; total: int; failures: list[Failure]         # ranking quality (top-1 = best-ranked hit)
    outcomes: dict[str, int]    # decision quality: auto_correct, auto_wrong, clarified_expected_in_top5, clarified_expected_missing, no_results
def score(queries: list[dict], rank_fn: Callable[[str], list[str]], decide_fn: Callable[[str], tuple[str, list[str]]] | None = None) -> EvalResult
```
"Top-1" always means the best-ranked hit, even when `search_products` would clarify; the `outcomes` counts say what the agent would actually have done. `python eval/run_eval.py --config raw|untuned|tuned` writes `eval/results/<config>.json` and prints top-1, top-5, outcomes and failing query names (`raw` has no decisions).

- [ ] **Step 1: Write failing tests:** `test_score_counts_top1_and_top5`, `test_score_lists_failing_queries_by_name`, `test_outcomes_classify_each_decision` (stub rank and decide over 5 fake queries covering all five outcome keys).
- [ ] **Step 2: Implement `score`**, run tests, PASS.
- [ ] **Step 3: Implement `eval/run_eval.py`** with the three configs. Run `raw` and `untuned` with the real embedder. Expected: raw = 10/20 top-1 (the brief's number); untuned near 17/20 (the spike). If raw ≠ 10/20, stop and investigate.
- [ ] **Step 4: Pick exactly one tuning change.** Name the metric it targets before running: a ranking weight (`w_kw`, `w_sem`, `both_bonus`) targets top-1/top-5; `floor` or `margin` targets `outcomes` (they cannot move top-1). Run `tuned`, and record all three results with failing query names and outcomes in `docs/eval-notes.md`, with the `min_sem` calibration from Task 4. Add the note that the change is judged on the same 20 queries and is not proof of generalisation. Set the final `SearchConfig` defaults and note why. The auto-select rule must send TORQMAX to `needs_clarification` or the notes must say why it does not.
- [ ] **Step 5: Commit** `feat: eval harness and recorded results`.

### Task 6: State schema, reducers

**Files:** Modify `agent_app/state.py`; Test `tests/test_state.py`.

**Interfaces:** Produces:
```python
class ShortlistItem(TypedDict): product_id: str; name: str; quantity: int; unit_price: float | None; currency: str | None
@dataclass
class Replace: items: list[ShortlistItem] = field(default_factory=list)
def add_shortlist_items(existing: list[ShortlistItem] | None, update: list[ShortlistItem] | Replace | None) -> list[ShortlistItem]
def merge_pending(existing: dict[str, dict] | None, update: dict[str, dict | None] | None) -> dict[str, dict]   # a None value deletes that key
class CatalogAgentState(AgentState):   # AgentState from langchain.agents (path proven in Task 1)
    selected_product: dict | None
    shortlist: Annotated[list[ShortlistItem], add_shortlist_items]
    pending: Annotated[dict[str, dict], merge_pending]
```

- [ ] **Step 1: Write failing tests:** `test_adds_new_item_to_none`; `test_same_id_sums_quantities` (5 + 2 → 7, one line); `test_batch_with_duplicate_ids_in_one_update` (A5, B3, A2 → A7, B3); `test_preserves_insertion_order`; `test_replace_clears_and_resets` (`Replace([x])` → `[x]`; bare `Replace()` → `[]`); `test_replace_wins_over_existing_and_later_adds_still_merge`; `test_does_not_mutate_inputs`; `test_merge_pending_adds_and_deletes_key`.
- [ ] **Step 2: Run** (FAIL), **implement** (return new lists, never mutate), **run** (PASS).
- [ ] **Step 3: Commit** `feat: agent state and reducers`.

### Task 7: Tools

**Files:** Modify `agent_app/tools.py`; Test `tests/test_tools.py`.

**Interfaces:** Consumes `Catalog`, `HybridSearch`, `fit`, `compact_row`, `CatalogAgentState`, `Replace`. Produces `build_tools(catalog: Catalog, search: HybridSearch) -> list[BaseTool]` returning, by name:
- `search_products(query: str, quantity: int | None = None, category: str | None = None, tool_call_id: Annotated[str, InjectedToolCallId])` **async**; the blocking embed/rank runs through `asyncio.to_thread`. Returns a `Command`. `selected`: updates `selected_product` (compact row), deletes this query's `pending` key, ToolMessage JSON `{"status":"selected","confidence":<top score, 0..1, 2 dp>,"product":{..., "score":<its score>}}`. `needs_clarification`: ToolMessage JSON `{"status":"needs_clarification","confidence":<top score>,"question":"Which one did you mean?","choices":[<=5 `choice_row`s, each with its "score"]}` (the brief's tool table: "returns scored results with a confidence"); sets `pending[query] = {"quantity": quantity, "choices": [ids]}` **only when `quantity` is given** (so a plain browsing search never leaves stale entries in the prompt). `no_results`: `{"status":"no_results","message":<friendly>,"suggestions":[<=5 categories]}`.
- `get_product_details(product_id: str) -> dict`: full row with description trimmed by `fit`; unknown id returns `{"status":"not_found","message":...}`.
- `add_to_shortlist(items: list[{product_id: str, quantity: int}], replace: bool = False, tool_call_id: InjectedToolCallId) -> Command`. Per item status: `added`, `invalid_quantity` (anything but a real int ≥ 1 and ≤ 10,000; `bool` rejected), `unknown_id` (id not in catalog). Valid items update `shortlist` (via `Replace(items)` if `replace`), and delete the matching `pending` entries. The ToolMessage lists every item's status.
- `get_shortlist(state: Annotated[dict, InjectedState]) -> dict`: `{"items":[...],"totals":{"MYR": float},"unpriced":[product_id,...]}`; totals sum priced items only; never reads the catalog.

All returned payloads pass through `fit`.

- [ ] **Step 1: Write failing tests (search_products, details):** `test_search_selected_updates_state`; `test_search_clarification_returns_five_choices_and_sets_pending` (quantity kept in `pending`); `test_search_without_quantity_leaves_pending_untouched`; `test_search_no_results_has_suggestions`; `test_search_is_a_coroutine_function`; `test_p0061_details_within_2000_chars`; `test_details_unknown_id_is_graceful`.
- [ ] **Step 2: Write failing tests (shortlist):** `test_batch_adds_all_valid_items`; `test_partial_failure_adds_good_items_and_reports_bad` (`[A:5, B:0, "ZZZ":1]` → A added, B `invalid_quantity`, ZZZ `unknown_id`); `test_quantity_edge_cases` (`0, -3, 2.5, "5", True, 10**9` all `invalid_quantity`; Review Focus 2); `test_replace_flag_resets_list`; `test_get_shortlist_total_with_null_price` (P-0053 listed under `unpriced`, total excludes it, no exception; Review Focus 1); `test_get_shortlist_empty`.
- [ ] **Step 3: Run** (FAIL), **implement** `build_tools`, **run** (PASS). Tools are exercised by invoking them with a state dict, no LLM.
- [ ] **Step 4: Commit** `feat: the four catalog tools`.

### Task 8: Middleware, model config, agent wiring

**Files:** Modify `agent_app/middleware.py`, `agent_app/agent.py`; Create `agent_app/config.py`, `tests/test_agent.py`.

**Interfaces:** Produces:
- `config.make_model() -> BaseChatModel`: `ChatOpenAI` from `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` (loads `.env`); raises `ConfigError("...set LLM_API_KEY in .env...")` when the key or model is missing.
- `middleware.shortlist_context` (a `wrap_model_call` middleware): before each model call, appends to the system message one line of current shortlist items and the open `pending` entries (query, quantity, choice ids), so an answer to a clarification lands on the right item with its quantity.
- `agent.SYSTEM_PROMPT`: rules: ids only from search results; never invent a follow-up question when a tool asked one; present the tool's choices verbatim; after the user picks a choice, call `get_product_details` for it (required by the brief) before adding; for a batch, search each item (passing its quantity), then make one `add_to_shortlist` call for resolved items, and report the rest.
- `agent.build_agent(model: BaseChatModel, *, checkpointer=None, catalog: Catalog | None = None, search: HybridSearch | None = None)` returning a `create_agent(...)` graph with `state_schema=CatalogAgentState`, the tools from `build_tools`, and the middleware. Tests use `ScriptedChatModel` from Task 1 and drive the graph with `ainvoke`.

- [ ] **Step 1: Write failing tests:** `test_make_model_requires_key`; `test_middleware_injects_shortlist_and_pending_into_system_message` (scripted model captures the request); `test_agent_batch_partial_failure_end_to_end` (script: two `search_products` calls, one ambiguous; then `add_to_shortlist` for the resolved one; assert final state has one item and `pending` has one entry); `test_agent_merges_quantities_across_turns` (same `thread_id` with an in-memory checkpointer: add 5, then add 2, `shortlist[0].quantity == 7`).
- [ ] **Step 2: Run** (FAIL), **implement**, **run** (PASS).
- [ ] **Step 3: One-turn live check (needs the user's `LLM_API_KEY` and a chosen tool-capable free model in `.env`; stop and ask if absent).** Send "add 5 of hex bolt m12 50 and 3 of brass cable gland pg16" through the real model. Expected: one `add_to_shortlist` call whose `items` argument is a well-formed list of objects, shortlist of two lines. This is the biggest unknown (free models and list-of-object arguments). If it fails repeatedly, try another free model, and if none works, fall back to a single-item `add_to_shortlist` called once per item and tell the user.
- [ ] **Step 4: Commit** `feat: agent, middleware and model config`.

### Task 9: Terminal chat loop

**Files:** Create `agent_app/cli.py`, `tests/test_cli.py`.

**Interfaces:** Produces `async cli.run_turn(agent, thread_id: str, user_text: str) -> str` (uses `agent.ainvoke`; returns the assistant's reply, or a one-line friendly message when the model raises: rate limit, network, auth; Review Focus 5) and `cli.main(argv: list[str] | None = None) -> int` (drives `run_turn` with `asyncio.run`) with `--transcript PATH` (appends the exchange as markdown). Run: `.venv/bin/python -m agent_app.cli`.

- [ ] **Step 1: Write failing tests:** `test_run_turn_returns_reply_text`; `test_run_turn_converts_model_exception_to_message` (scripted model raising) ; `test_main_missing_key_prints_setup_hint_and_returns_nonzero`; `test_transcript_file_is_written`.
- [ ] **Step 2: Run** (FAIL), **implement**, **run** (PASS).
- [ ] **Step 3: Commit** `feat: terminal chat loop`.

### Task 10: Live demos

**Files:** Create `demos/01-ambiguous-search.md`, `demos/02-state-across-turns.md`, `demos/03-error-case.md`, `demos/04-batch-operations.md`.

**Interfaces:** Consumes `cli.main --transcript`. **Needs the user's `LLM_API_KEY` and a chosen free OpenRouter model with tool support in `.env`**; stop and ask if absent.

- [ ] **Step 1: Record** demo 1 (e.g. "mcb" → choices → pick one → `get_product_details`), demo 2 (add items over several messages, view shortlist with merged quantities and total), demo 3 (an invalid quantity or an unknown product, handled), demo 4 (a batch: "add 5 hex bolt m12 50, 3 brass cable gland pg16, 2 mcb, 0 safety boots": two added, "mcb" asks a clarification, the boots rejected).
- [ ] **Step 2: Read each transcript** and check: no invented question, no invented id, quantities merged. Re-record any that fail; if a free model repeatedly misbehaves, switch model through `.env` and note it in the write-up.
- [ ] **Step 3: Commit** `docs: demo transcripts`.

### Task 11: Write-up, README, submission readiness

**Files:** Modify `docs/WRITEUP.md`; Create `README.md` (move the kit's original to `docs/STARTER_README.md` with `git mv`); Test: manual checklist.

**Interfaces:** Consumes `docs/service-audit.md`, `docs/eval-notes.md`, `eval/results/*.json`, the demos. This is the most-graded deliverable, so it is done before the UI. The brief says the write-up must reflect the candidate's own thinking, so the agent produces a **draft with the facts filled in** and the user edits it in their own words; the agent never ships its prose as final.

- [ ] **Step 1: Draft `docs/WRITEUP.md`** (1 to 2 pages, sections a to e from the spec). (a) formula, weights, floor, margin and `min_sem`, the trade-off, and when auto-select goes wrong (TORQMAX-style stubs, brand names like "dynabolt", a long row stealing results). (b) from the service audit. (c) the three runs with failing query names and outcomes, plus the spike comparison and the 20-query overfitting caveat. (d) what the id check in `add_to_shortlist` stops (ids not in the catalog) and what it does not (a real id the agent never searched for; the system prompt is advisory only). (e) one improvement. Mention that 2,000-char trimming drops long descriptions first and why.
- [ ] **Step 2: User edit pass.** Ask the user to rewrite the draft in their own words and correct any claim they cannot defend. Do not mark this step done until they say so.
- [ ] **Step 3: Write `README.md`**: setup (venv, `pip install -r requirements.txt`, `.env` from `.env.example`), how to run the terminal loop, the tests (`pytest -m "not slow"`) and the eval, and where the demos and write-up are.
- [ ] **Step 4: Ask the user whether to keep `docs/superpowers/` (design doc and this plan, which carry an agent-worker header) in the submission repo or remove it before pushing.** Act on their answer.
- [ ] **Step 5: Verify from a clean checkout:** `git clone` to a temp dir, create venv, install, run `pytest -m "not slow"` and `python eval/run_eval.py --config untuned`. Expected: tests PASS, eval prints numbers.
- [ ] **Step 6: Commit** `docs: write-up and README`.
- [ ] **Step 7: Hand to the user** (not done by the agent): create the GitHub repo, push and submit.

### Task 12: Streamlit UI (optional; cut first if time slips)

**Files:** Create `app.py`, `agent_app/ui_helpers.py`, `tests/test_ui_helpers.py`; Modify `README.md`, `requirements.txt` if needed.

**Interfaces:** Produces `ui_helpers.choices_from_tool_message(content: str) -> list[dict]` (empty list unless `status == "needs_clarification"`) and `ui_helpers.shortlist_rows(state: dict) -> list[dict]` (row with name, quantity, unit price or "unavailable", line total) plus a totals string. `app.py`: chat panel, sidebar shortlist read from the checkpointer state for the session's `thread_id`, clarification choices as buttons whose click sends an ordinary user message (e.g. `I choose P-0004`), model errors shown as one-line friendly messages (Review Focus 5). The agent is driven with `asyncio.run(agent.ainvoke(...))`; agent and embedder cached with `st.cache_resource`; `thread_id` in `st.session_state`. Run: `.venv/bin/streamlit run app.py`.

- [ ] **Step 1: Write failing tests** for `choices_from_tool_message` (clarification, selected, malformed JSON → `[]`) and `shortlist_rows` (null price shows "unavailable").
- [ ] **Step 2: Run** (FAIL), **implement helpers**, **run** (PASS).
- [ ] **Step 3: Implement `app.py`**, run it, and walk through demo 1 and demo 4 in the browser. Confirm: buttons send a message, shortlist panel updates, an invalid key shows the friendly error.
- [ ] **Step 4: Add a "Run the UI" section to `README.md`** and re-run the clean-checkout check from Task 11 Step 5.
- [ ] **Step 5: Commit** `feat: streamlit UI`.
