# 02 Guard

`control/guard.py`, `inspect()`. Rejects requests that should never reach the GPU. It looks only at the request, so it's the cheapest check, and it runs first.

Adapted from the instructor's Class 6 `app/guardrails.py`, `inspect()`: same limits, reason codes and order.

## Rules, in order

All rejections are `400`.

| Reason | Fires when |
|---|---|
| `model_not_allowed` | `model` isn't the served model (`SERVED_MODEL`, default `texttinyllama`) |
| `no_messages` | `messages` is missing, empty or not a list |
| `stream_not_supported` | `stream` is `true` |
| `bad_max_tokens` | `max_tokens` can't be read as a number by Python's `int()`, or is 0 or less. Decimals are cut, so 3.7 becomes 3, and the string `"12"` is accepted |
| `prompt_too_long` | the message text is over 8,000 characters |
| `empty_prompt` | the message text is blank |

`max_tokens` is never rejected for being too high: anything over 512 is capped at 512, and a missing or null `max_tokens` becomes 512. The cleaned request (with the capped value) is what the rest of the gateway sees and what the worker receives.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Measure prompt length | Characters (8,000) | Tokens | The guard runs before the tokenizer and should cost nothing. 8,000 characters is roughly 2,000 tokens, about TinyLlama's 2,048-token window. Admission counts real tokens later and enforces the exact window (`too_long_for_model`). The window holds prompt and output together, so with the default `max_tokens` of 512, a prompt over 1,536 tokens (about 6,000 characters) is refused by admission first. |
| Too-high `max_tokens` | Cap at 512 (as hers does) | Reject | A client asking for 4,000 tokens still gets an answer (if its prompt fits in the rest of the window). 512 keeps one request's KV use and run time bounded. |
| Missing `max_tokens` | Default to 512 (as hers does) | Use vLLM's default | vLLM would allow generating up to the rest of the context window, so admission couldn't know how much KV the request will hold. |
| Streaming | Reject for now | Pass through | The gateway reads the whole answer before returning it. Passing `stream: true` would break clients silently. Removed once the gateway streams. |
| Model check | One served model | Her allowlist | We serve one model. Overflow sends some requests to a second, under its own name ([06](06-overflow.md)). |

## Changes from hers

- Text only: no vision checks.
- One served model instead of an allowlist.
- Only `messages`: no `prompt` field and no `max_new_tokens` alias.
- No tenant field added to the request (hers sets `tenant` to `lab`). Ours comes from the `X-Tenant` header in admission.
- New checks: `no_messages`, and `stream_not_supported` until the gateway streams.

## Known gaps

- `message_text()` joins only the message text. vLLM also adds the chat template's role markers, so the true prompt is a little longer than what the guard measures. Admission's token count includes them.
- Message roles aren't checked.

## Tests

`tests/test_guard.py`: one test per rule, plus the default, the cap, null `max_tokens` and OpenAI-style text parts. `test_rejected_request_never_reaches_worker` in `tests/test_gateway.py` proves a guard rejection never reaches the worker.
