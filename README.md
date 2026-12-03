# Product Catalog Research Agent

A LangChain 1.0 `create_agent` agent that finds products in a 63-product industrial catalog with hybrid (keyword + embedding) search, asks which one when it is unsure, and keeps a shortlist with quantities and totals. It is instructed to answer requests that are not about the catalog or the shortlist, and attempts to make it ignore, change or reveal its rules, in one sentence with no tool call; `demos/05-off-topic-and-override.md` shows it doing so. "What do you sell?" and requests to list the whole catalog or its categories are answered with the category names, without a search: the agent has no tool that lists products, and the UI's catalog browser shows them all. It runs as a terminal chat loop; the search and its 20-query eval need no language model and no API key.

## Requirements

- Python 3.12 (developed and tested with 3.12.7).
- An API key for an OpenAI-compatible endpoint (OpenRouter by default) or for the Claude API, and a model that supports tool calling. Only the chat loop and the UI need it; the tests and the eval do not.
- The first run that uses the hybrid search (the chat loop, the UI, the `untuned` or `tuned` eval, or the slow tests) downloads the embedding model `all-MiniLM-L6-v2` (about 90 MB) from Hugging Face once; after that it loads from the local cache.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

If your Python 3.12 has another command name (for example `py -3.12` on Windows), use that to create the venv.

`requirements-lock.txt` records the exact version of every installed package the tests and eval results were produced with (macOS on Apple silicon, Python 3.12.7). If a newer indirect dependency breaks the install or the tests, install with it as a constraints file: `.venv/bin/pip install -r requirements.txt -c requirements-lock.txt`.

Then edit `.env`:

- `LLM_PROVIDER`: leave empty for an OpenAI-compatible endpoint, or `anthropic` to call the Claude API directly (for example with `LLM_MODEL=claude-haiku-5-5`; `LLM_BASE_URL` is then ignored). On the Claude path thinking is off, because the system prompt changes between calls, and no `temperature` is sent.
- `LLM_API_KEY`: your API key.
- `LLM_MODEL`: a model id that supports tool calling. The demos in `demos/` were recorded with `nvidia/nemotron-3-ultra-550b-a55b:free`.
- `LLM_BASE_URL`: the endpoint; defaults to `https://openrouter.ai/api/v1`.

`.env` is git-ignored. Never commit it.

## Which model, and why

- **Testing and the transcripts in `demos/`:** the free `nvidia/nemotron-3-ultra-550b-a55b:free` on OpenRouter.
- **The demo video:** `claude-haiku-5-5` through the Claude API, because the free model took too long per reply for a recording. In the live checks of 2 December a free-model turn typically took 8 to 15 seconds (the slowest about 55), and the free tier stops at 50 requests a day. In a run of the demo script on 3 December, Claude Haiku 5.5 replies took about 1 to 5 seconds. The two were not timed on identical runs.
- Switching is a `.env` change (`LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`). The search and the eval use no language model, so the eval numbers do not depend on this choice.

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

- "Browse the catalog", above the chat, is a read-only table of every product (id, code, name, category, price, unit, stock) with a category filter. It reads the catalog directly and does not go through the agent, so it makes no model call and works without an API key.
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
| `agent_app/tools.py` | the four tools: `search_products` (a request for a whole category returns every product of it, unranked), `get_product_details` (asks how many after a pick with no quantity), `add_to_shortlist`, `get_shortlist` |
| `agent_app/agent.py` | the system prompt and the `create_agent` wiring |
| `agent_app/services.py` | `Catalog`, a copying and correctly filtering wrapper over `CatalogService`, and `fit`, the 2,000-character cap on tool results |
| `agent_app/search.py` | hybrid scoring and the select / clarify / no-results decision |
| `agent_app/middleware.py` | the model-call middleware that adds pending choices and the shortlist to the prompt and gives any tool call left without a result an error result in what the model is sent, and the tool-call middleware that turns errors into short JSON and caps every tool message |
| `agent_app/config.py` | builds the chat model from `.env`: an OpenAI-compatible endpoint or the Claude API |
| `agent_app/cli.py` | the terminal chat loop |
| `app.py` | the Streamlit UI: catalog browser, chat panel, clarification buttons and the shortlist side panel |
| `agent_app/ui_helpers.py` | pure helpers for the UI: catalog table rows and categories, clarification choices from a tool result, shortlist rows and the totals line |
| `agent_app/evaluation.py` | the eval's scoring (top-1, top-5, decision outcomes), used by `eval/run_eval.py` |

The agent is driven with `ainvoke` only: its two middlewares are async, so a sync `invoke` raises. The genuinely async tool is `search_products`, a coroutine that awaits the search in a worker thread (`asyncio.to_thread`) so the event loop is not blocked while it embeds the query.

`catalog/` and `data/` are the starter kit, unchanged.

## Development process

This project was built with an AI coding assistant under a spec-first process. AI output was reviewed and corrected at every stage; nothing was accepted on trust.

| Stage | AI assistant | Me |
|---|---|---|
| Requirements and design | Drafted the design from the task brief | Reviewed it, chose between the options, approved it |
| Plan | Split the design into 12 tasks, each with its tests named in advance | Approved the plan |
| Implementation | Built each task test-first | Reviewed the result and directed the revisions |
| Review | Reviewed each task against the brief in a separate pass, then fixed and re-checked the findings; ran a final review of the whole project | Decided the design questions the reviews raised |
| Verification | Automated tests, the eval runs, a clean-checkout check, live runs against a real model (the transcripts in `demos/`) | Tested the agent end to end and recorded the demo video |
| Write-up | Collected the facts and numbers | Wrote the reasoning and conclusions |

**Decisions I made:** the search backend (sentence-transformers plus keyword, after comparing it with TF-IDF), the batch bonus and its partial-failure rule, the cautious auto-select behaviour, the model used for the live run, and the improvement proposed in the write-up.

The design document and the plan are in `docs/superpowers/`. They are working documents, kept to show the process; a private link and notes about correspondence, repository visibility and the deadline have been removed.

## Documents

- `docs/WRITEUP.md`: the write-up.
- `docs/eval-notes.md`: the three eval runs, the one tuning change and the `min_sem` calibration.
- `docs/service-audit.md`: what was checked in `CatalogService` and the catalog data, and what was wrong.
- `demos/`: five transcripts from the live runs (ambiguous search, state across turns, error cases, batch operations, and off-topic and override requests); `demos/README.md` says what each shows, the messages typed and how to reproduce one.
- `docs/STARTER_README.md`: the starter kit's original README.
