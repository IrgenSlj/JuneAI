# 013 How the local models call tools

Status: done, 2026-12-12. Synthetic prompts only. The probe script and the
raw streams stay local in `research/agent-loop/probe/`.

## Question

How do the models already in this Mac's Ollama (0.40.21) behave in a
multi-round tool loop through the OpenAI-compatible stream, and which
failures must E2's loop absorb?

## Hypothesis

The 8B model calls tools correctly. The 3B model picks the right tool but
breaks argument types. Every model accepts tool results and answers.

## Cheapest experiment

Four tools with strict schemas (`log_water{ml: integer}`,
`add_event{title, start, minutes: integer}`, `get_weather{city}`,
`search_notes{query}`) and four prompts:

- a water log;
- a calendar event;
- arithmetic that needs no tool;
- a water log plus a weather question in one message.

Three runs per prompt per model, one for qwen3-coder and gemma4 e2b. Each
call was checked against its schema. Then a second round sent
`{"ok": true}` back as every tool's result.

## Result

| Model | Runs | Right tools | Calls valid to schema | First round |
| --- | --- | --- | --- | --- |
| qwen3:8b | 12 | 12 | 12 of 12 | 6.6-20.1 s; it thinks first (550-1,300 chars) |
| qwen3-coder:30b | 4 | 4 | 4 of 4 | 15.6 s while loading, then 0.5-2.0 s |
| llama3.2:3b | 12 | 8 of 9 tool prompts | 4 of 11 | 0.3-0.9 s after loading |
| gemma4 e2b, e4b | 16 | - | - | HTTP 500: "Failed to load mmproj model" |
| phi3:mini | 4 | - | - | HTTP 400: "does not support tools" |

Surprises first:

- **The 3B model invents results.** The second round returned `{"ok": true}`
  to the weather question.
  - llama3.2 reported a Lisbon forecast (18 °C) in 3 of 3 runs.
  - qwen3:8b reported one in 1 of 3 runs, and said no details came back in
    the other 2.
  - qwen3-coder said it had no data.
- **The 3B model types numbers as strings.** In 7 of the 8 calls that needed
  an integer it sent a string: `"300"`, `"60"`, `"250"`. Each was an exact
  decimal literal, so a lossless string-to-integer step would have
  repaired all 7 calls.
- **The 3B model prints fake calls.** On the arithmetic prompt it answered
  in 3 of 3 runs with call-shaped JSON as plain text, for example
  `{"name":"multiply","parameters":{"a":17,"b":3}}`, and finished `stop`.
  No real call was made, and no tool named `multiply` exists.
- In one of three runs, llama3.2 dropped half of the two-part request.

Facts the codecs and loop can rely on:

- All 27 call ids were `call_` plus 8 lowercase letters or digits, unique
  across the whole probe.
- Every call arrived whole in one chunk, so arguments did not stream.
- `finish_reason` was `tool_calls` or `stop`.
- Every model accepted the tool messages and answered in round two.
- Ollama's `/api/show` lists `capabilities`, for example `tools` and
  `thinking`. phi3:mini lacks `tools`, so a refusal is predictable before
  any request is sent.

## Decision

- **E2:** validate arguments against the schema before any tool runs. Add
  one lossless coercion, from an exact string literal to the integer,
  number or boolean the schema asks for, and record each coercion on the
  entry. The rule's exact shape waits on the schema research.
- **E2:** never parse text into tool calls. Text that looks like a call
  stays text.
- **Alignment register:** a result with no content invites an invented
  answer. Tools must say plainly what they did and did not return. This is
  a sandbox target for E7.
- **Catalog:** read Ollama's capabilities so the user cannot pick a model
  without tool support for a run that needs tools. This lands with the
  model router, not E2.
- **Development models:**
  - qwen3:8b is the reliable tool model.
  - qwen3-coder:30b is the fast one once loaded.
  - llama3.2:3b is the target for testing sloppy arguments.
  - The gemma4 models need a re-pull or a newer Ollama before they can be
    measured.
