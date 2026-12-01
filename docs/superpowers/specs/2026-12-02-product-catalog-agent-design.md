# Product Catalog Research Agent: Design

Date: 2026-12-02. Status: draft for approval. Size: a project.

## 1. Intent and why

This is the SuDu AI "AI Engineer Full time Pretask". They use it instead of a live
coding round. The brief says they care about judgment more than output volume: the
write-up, the named failing queries, and honesty about limits count for more than
polish. The goal is a small, finished, well-explained submission, not a big one.

Every hard requirement below comes from the brief, a private page that is not linked here.

What we build: a shopping-assistant agent over a 63-product catalog. A user types in
plain language. The agent finds products, asks which one when it is unsure, and keeps
a shortlist with quantities and a running total.

## 2. Goals, non-goals, anti-goals

Goals
- Meet every hard requirement in section 3, on the pinned versions.
- Hybrid search (semantic + keyword) with a scoring formula we can explain and defend.
- A reproducible 20-query eval reporting top-1 accuracy before and after one tuning
  change, with the names of failing queries.
- A write-up that shows we understand the system, including where it breaks.
- Bonus: batch operations ("add 5 of A and 3 of B" in one turn).
- A simple Streamlit UI over the same agent (user's choice, not required by the brief).

Non-goals
- No architecture diagram in the write-up (the brief says so).
- No editing of `data/products.json` or `catalog/service.py`.
- No second bonus (the brief allows at most one).
- No auth, persistence beyond a session, deployment, or multi-user support.
- No tuning loop to maximise the eval score.

Anti-goals (a failure even if it technically works)
- Overfitting to the 20 eval queries, or hiding failures behind a single total.
- An agent that invents follow-up questions on top of what the tool asked.
- An agent that can add a product id it never got from search, with no acknowledgment
  of that hole in the write-up.
- Spending days on the UI. The brief says aim for one working day.
- Committing an API key.

## 3. Constraints (from the brief)

- `langchain==1.0.4`, `langgraph==1.0.3`. Use `create_agent` from `langchain.agents`.
  Not `create_react_agent` from `langgraph.prebuilt`: it has no `middleware` parameter.
- The agent needs: a system prompt governing tool choice and response behaviour; the
  four tools below; state with at least one custom reducer; at least one middleware
  wrapping the model call; at least one tool that is genuinely async.
- Tools: `search_products`, `get_product_details`, `add_to_shortlist`, `get_shortlist`.
  Use `InjectedState` where a tool reads state. Tools return `Dict[str, Any]` or a
  LangGraph `Command`.
- The brief's tool table (an image on the page, re-read 2 Dec) sets the required
  behaviour per tool: `search_products` "returns scored results with a confidence";
  `get_product_details` "takes a product id, returns price, stock, description";
  `add_to_shortlist` "must go through a custom state reducer that merges by id and sums
  quantities"; `get_shortlist` shows "the shortlist with a running total" and "reads agent
  state, not the catalog". So every `search_products` result carries a `confidence` and a
  `score` per product.
- Every tool result must fit in 2,000 characters. Some catalog rows exceed that. We
  decide what to drop and say why in the write-up.
- `search_products` return behaviour: one high-confidence match auto-selects and updates
  state; several matches below the threshold return the top 5 with
  `status: "needs_clarification"`; no match returns a friendly message with alternatives.
- State: `messages` (add_messages), `selected_product`, `shortlist` with reducer
  `add_shortlist_items`. The reducer appends new items, sums quantities for the same id,
  and supports a replace signal that clears and resets the list.
- On `needs_clarification` the tool owns the question. The agent presents the tool's
  choices, the user picks, the agent calls `get_product_details`. The agent must not add
  questions of its own.
- Handle at least two error cases gracefully (product not found, invalid quantity).
- Submit a GitHub repo with separate modules for state, tools, agent and services,
  `requirements.txt`, a README with setup and run instructions, the write-up and the
  demo.
- Write-up (1 to 2 pages): (a) scoring formula, weights, thresholds, trade-offs and when
  auto-select goes wrong; (b) what we verified about `CatalogService` and how, and what
  was wrong; (c) eval numbers before and after, with failing query names; (d) what stops
  the agent calling `add_to_shortlist` with an id it invented, and honestly if nothing
  does; (e) one improvement with more time.
- Demo: three short recordings or transcripts: an ambiguous search through clarification
  to selection; state across turns with merged quantities then a shortlist view; one
  handled error case.

## 4. Approaches considered and decisions

Decided by the user
- Semantic half of hybrid search: **sentence-transformers + keyword**. Chosen after a
  throwaway spike on the 20 eval queries (same untuned formula for all variants):

  | Variant | Top-1 | Top-5 |
  |---|---|---|
  | Baseline `CatalogService` | 10/20 | 12/20 |
  | Keyword only | 10/20 | 14/20 |
  | TF-IDF only | 12/20 | 18/20 |
  | TF-IDF + keyword | 13/20 | 18/20 |
  | Sentence-transformers only | 16/20 | 16/20 |
  | Sentence-transformers + keyword | 17/20 | 19/20 |

  Rejected: TF-IDF + keyword (easier install, but 4 queries worse and it misses synonym
  queries such as "fluorescent worker jacket" and "spike arrestor"). The trade-off we
  accept is a heavier install (PyTorch plus a ~90 MB model, `all-MiniLM-L6-v2`).
- Bonus: **batch operations**. Rejected: progressive disclosure (`load_category_info`),
  which adds a fifth tool and more design to defend in one day.
- Partial failure in a batch (**Option A**): add the resolved items immediately and report
  a per-item status; ask only about the unresolved items. Rejected: hold everything
  until all items are clear.
- UI: **Streamlit**. Rejected: Gradio (clunky buttons and side panel), Chainlit (less
  familiar), FastAPI + hand-written HTML/JS (most code, competes with the core).

My calls (the user did not decide these; they can be overridden)
- **Interface order:** core first (service wrapper, search, eval, state, tools, agent, a
  terminal chat loop). The Streamlit UI is a thin layer over the same agent and is cut
  first if time slips. Demos must be recordable from the terminal.
- **UI behaviour:** chat panel and shortlist side panel. Clarification choices render as
  buttons, but a click sends an ordinary user message, so the agent stays in the loop
  (the brief requires the agent to call `get_product_details` after the pick). The
  shortlist panel reads the agent's state (LangGraph in-memory checkpointer, one
  thread id per browser session) and never keeps its own copy.
- **Model:** OpenRouter free model, reached through `ChatOpenAI` with a custom
  `base_url`. Model name, URL and key come from environment variables with a
  `.env.example`; the key is never committed or pasted into chat. Pick a free model
  that advertises tool support; free tiers are rate-limited and models come and go, so
  the config must make switching to Ollama, Claude or OpenAI a one-line change.
- **Confidence rule:** the brief prescribes no form for the threshold. Auto-select only
  when the top hybrid score clears an absolute floor AND leads the runner-up by a margin.
  A near-tie (like TORQMAX, P-0042 vs P-0043) therefore returns `needs_clarification`.
  Scores are normalised to 0..1 before merging so the floor means the same thing for every
  query. Floor and margin values are the builder's to choose and justify in write-up (a).
- **Eval numbers reported:** three runs, with failing query names for each: raw
  `CatalogService` (10/20, the brief's reference), the untuned hybrid, and the hybrid after
  exactly one tuning change. "Before and after" in the brief means untuned hybrid vs tuned
  hybrid. With the untuned hybrid already near 17/20 there is little headroom, so the
  write-up says plainly that the change is judged on the same 20 queries and is not proof
  of generalisation.
- **Search and eval run offline,** with no LLM. The before/after numbers are therefore
  reproducible even if the free model is down. The eval script lives in `eval/` and
  prints failing query names, not just totals.
- **Semantic backend:** behind a small function boundary in `services.py`. Only
  sentence-transformers ships. TF-IDF is not shipped; the spike numbers above are the
  evidence recorded in the write-up. Cache the 63 product embeddings at startup.
- **Batch tool shape:** `add_to_shortlist` takes a list of `{product_id, quantity}` and
  returns a status per item (added, invalid quantity, unknown id). One tool, still the
  four required, and it does not depend on the model making parallel tool calls.
  Ambiguity is resolved earlier, at the search step, per item.
- **Wrapper over `CatalogService`:** `catalog/service.py` cannot be edited, so
  `services.py` applies its own category filtering and paging on top of it, with tests
  that prove each bug below.
- **Order of work:** baseline eval on the raw service, then search and its eval, then
  state and reducer, tools, agent, terminal loop and demos, then the UI, and the write-up
  last when we know what we actually found.

## 5. Known facts about the starter kit

Verified by reading the code and by the spike (the spike was throwaway and lives outside
the repo):
- The kit is public, stdlib-only Python, with no network, subprocess or eval. Safe to run.
- Baseline `CatalogService` search scores 10/20 top-1 (matches the brief).
- Suspected from reading and still to be proven with tests: `search()` builds a
  category-filtered list but never uses it, so the `category` argument does nothing;
  `page_mode="legacy"` paging drops offsets that are not a multiple of `limit` and
  repeats the last page past the end; `search_async` is `sleep(0)` plus a blocking call;
  `get_product` and `all_products` return the internal dicts, so callers can mutate the
  catalog.
- Data findings:
  - P-0042 is a brand stub ("TORQMAX", "No specification recorded") while the real
    wrench P-0043 has `TORQMAX` in its code field. Query "TORQMAX" fails in every variant.
    The right behaviour here may be clarification, not auto-select. Good material for
    write-up (a).
  - P-0061 is about 3,800 characters, the only row over the 2,000-character cap, and it
    also pulls wrong results (e.g. "rust loosener can").
  - Ids are inconsistent: most are `P-xxxx`, a couple look like `0090013`.
  - `price` is null on P-0053 (steel-toe boots) and `0090012`; `stock` is null on P-0008.
  - "dynabolt" (expected P-0007, an anchor bolt) cannot be solved from the product text:
    it is a brand name. An honest failure.
- Eval caveat: 20 queries is small, so choosing a backend from them is mild tuning on the
  test set. State this in the write-up.

## 6. Left to the builder

- The exact scoring weights, the confidence threshold and the one tuning change (record
  before and after, with failing query names).
- The middleware to add (for example trimming, logging, or enforcing tool-result size).
- What the async tool is (for example async search wrapping the blocking call correctly).
- How to hold pending batch items so a user's answer to a clarification lands on the right
  item and keeps its quantity: either an extra state field or messages only. The brief's
  `AgentState` shows three fields; keep those and add at most one more if needed.
- How to guard `add_to_shortlist` against invented ids: at minimum validate that the id
  exists in the catalog; optionally also require that search returned it earlier in the
  session. Whatever is built, write-up (d) states honestly what it does and does not stop.
- What to drop from long rows to fit 2,000 characters, and the reasoning.
- The reducer's rule for a replace signal arriving inside a batch.
- Which free OpenRouter model, and how to resolve `langchain-openai` against the pinned
  `langchain==1.0.4`.
- Moving the kit's original `README.md` to `docs/` and writing the submission README.
- Test layout, and how the demos and transcripts are captured.
