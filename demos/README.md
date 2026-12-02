# Demo transcripts

Recorded on 2 December 2026 with `nvidia/nemotron-3-ultra-550b-a55b:free` on OpenRouter, on the final code. Each file is the unedited output of the chat loop's `--transcript` option.

- `01-ambiguous-search.md`, for "ambiguous search → clarification → selection": "mcb" returns `needs_clarification` (the tool's question, five choices); the user picks P-0025; the agent calls `get_product_details` and stops.
- `02-state-across-turns.md`, for "state across turns": 5 tape measures, 2 more, then 3 distribution boards; one tape-measure line at 7, and the tool's total, 639.0 MYR.
- `03-error-cases.md`, for "one error case, handled gracefully": quantity 0 (`invalid_quantity`), an unknown id (`not_found`), and an unpriced item left out of the total.
- `04-batch-operations.md`, the batch bonus: four items in one message; the two resolved ones added at once, a question only about "mcb", then the pick added with its remembered quantity.

## Reading a transcript

`## User` is the message typed; each `### Tool call` is a tool with the arguments the model sent, followed by its `### Tool result`; `## Assistant` is the reply.

## Messages typed

- 01: `I need an mcb`; `I choose P-0025 for "mcb"`
- 02: `add 5 of tape measure 5m`; `add 2 more of tape measure 5m`; `add 3 of 8 way distribution board`; `show my shortlist`
- 03: `add 0 of tape measure 5m`; `show me the details of P-9999`; `add 2 of steel toe boots size 7`; `show my shortlist`
- 04: `add 5 of FST-HB-M12X50, 3 of tape measure 5m, 2 mcb and 0 of steel toe boots size 7`; `I choose P-0025 for "mcb"`; `show my shortlist`

To reproduce one, set up `.env` (see the main README), run this with a new file name (`--transcript` appends) and type the messages:

```bash
.venv/bin/python -m agent_app.cli --trace --transcript demos/<file>.md
```

A free model's replies vary from run to run.

## What to notice

- In 04 the model itself turned down the boots at quantity 0, without searching them or sending them to the tool; 03 shows the tool's own `invalid_quantity`.
- In 04's last reply the total is `get_shortlist`'s, but the model worked out the per-line amounts itself, against the prompt.
