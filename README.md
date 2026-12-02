# Product Catalog Research Agent

A LangChain 1.0 `create_agent` agent that finds products in a 63-product industrial catalog with hybrid (keyword + embedding) search, asks which one when it is unsure, and keeps a shortlist with quantities and totals. It runs as a terminal chat loop; the search and its 20-query eval need no language model and no API key.

## Requirements

- Python 3.12 (developed and tested with 3.12.7).
- An API key for an OpenAI-compatible endpoint (OpenRouter by default) and a model that supports tool calling. Only the chat loop needs it; the tests and the eval do not.
- The first run that uses the hybrid search (the chat loop, the `untuned` or `tuned` eval, or the slow tests) downloads the embedding model `all-MiniLM-L6-v2` (about 90 MB) from Hugging Face once; after that it loads from the local cache.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

If your Python 3.12 has another command name (for example `py -3.12` on Windows), use that to create the venv.

`requirements-lock.txt` records the exact version of every installed package the tests and eval results were produced with (macOS on Apple silicon, Python 3.12.7). If a newer indirect dependency breaks the install or the tests, install with it as a constraints file: `.venv/bin/pip install -r requirements.txt -c requirements-lock.txt`.

Then edit `.env`:

- `LLM_API_KEY`: your API key.
- `LLM_MODEL`: a model id that supports tool calling.
- `LLM_BASE_URL`: the endpoint; defaults to `https://openrouter.ai/api/v1`.

`.env` is git-ignored. Never commit it.

## Run the chat loop

```bash
.venv/bin/python -m agent_app.cli
.venv/bin/python -m agent_app.cli --trace --transcript chat.md
```

- `--trace` also prints each tool call and, for each result, its status, or its first 80 characters when it has no status (successful `add_to_shortlist`, `get_shortlist` and `get_product_details` results).
- `--transcript PATH` appends the conversation, with every tool call and result, to a markdown file.
- Type `quit` or `exit` (or press Ctrl-C or Ctrl-D) to leave.

## Run the UI

```bash
.venv/bin/streamlit run app.py
```

A small Streamlit page over the same agent, with the same `.env` settings as the chat loop.

- The chat panel shows the conversation. When a search needs a choice, the choices appear as buttons under the reply. A click sends an ordinary message (`I choose P-0004 for "hex bolt m8"`, naming the item the choice answers) to the agent, exactly as if you had typed it.
- The side panel shows the shortlist read from the agent's state: each item with its quantity, unit price and line total, and the total per currency. Items without a price show "unavailable" and are left out of the total. "New session" starts a fresh conversation and an empty shortlist.
- Without an API key the page shows the setup hint instead of the chat. A failed model call shows a one-line message, and you can send the next message as usual.

## Run the tests

```bash
.venv/bin/pytest -m "not slow"   # fast suite: no model download, no network, no API key
.venv/bin/pytest -m slow         # loads the embedding model; checks decisions on the eval queries and pins known failures outside them
```

## Run the eval

```bash
.venv/bin/python eval/run_eval.py --config raw       # the starter kit's CatalogService.search
.venv/bin/python eval/run_eval.py --config untuned   # hybrid search before the one tuning change
.venv/bin/python eval/run_eval.py --config tuned     # hybrid search as shipped
```

Each run prints top-1, top-5, the decision outcomes and the failing query names, and rewrites `eval/results/<config>.json`. No API key is needed.

## Modules

| module | what it holds |
|---|---|
| `agent_app/state.py` | `CatalogAgentState` and its reducers (shortlist merge with a replace signal, `pending`, last-write-wins `selected_product`) |
| `agent_app/tools.py` | the four tools: `search_products`, `get_product_details`, `add_to_shortlist`, `get_shortlist` |
| `agent_app/agent.py` | the system prompt and the `create_agent` wiring |
| `agent_app/services.py` | `Catalog`, a copying and correctly filtering wrapper over `CatalogService`, and `fit`, the 2,000-character cap on tool results |
| `agent_app/search.py` | hybrid scoring and the select / clarify / no-results decision |
| `agent_app/middleware.py` | the model-call middleware that adds pending choices and the shortlist to the prompt and gives any tool call left without a result an error result in what the model is sent, and the tool-call middleware that turns errors into short JSON and caps every tool message |
| `agent_app/config.py` | builds the chat model from `.env` |
| `agent_app/cli.py` | the terminal chat loop |
| `app.py` | the Streamlit UI: chat panel, clarification buttons and the shortlist side panel |
| `agent_app/ui_helpers.py` | pure helpers for the UI: clarification choices from a tool result, shortlist rows and the totals line |
| `agent_app/evaluation.py` | the eval's scoring (top-1, top-5, decision outcomes), used by `eval/run_eval.py` |

The agent is driven with `ainvoke` only: its two middlewares are async, so a sync `invoke` raises. The genuinely async tool is `search_products`, a coroutine that awaits the search in a worker thread (`asyncio.to_thread`) so the event loop is not blocked while it embeds the query.

`catalog/` and `data/` are the starter kit, unchanged.

## Documents

- `docs/WRITEUP.md`: the write-up.
- `docs/eval-notes.md`: the three eval runs, the one tuning change and the `min_sem` calibration.
- `docs/service-audit.md`: what was checked in `CatalogService` and the catalog data, and what was wrong.
- TO FILL after the live run: `demos/` will hold the demo transcripts (not recorded yet).
- `docs/STARTER_README.md`: the starter kit's original README.
