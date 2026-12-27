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
| `n_not_supported` | `n` (how many answers to generate) is set to anything but the whole number 1. Missing or null is fine; `2`, `0`, `"1"`, `1.0` and `true` are refused |
| `bad_max_tokens` | The output limit is `true`/`false`, can't be read as a whole number by Python's `int()` (including `NaN` and `Infinity`), or is 0 or less. Decimals are cut, so 3.7 becomes 3, and the string `"12"` is accepted. The output limit is `max_completion_tokens` if it is set, otherwise `max_tokens` |
| `prompt_too_long` | the message text is over 8,000 characters |
| `empty_prompt` | the message text is blank |

`max_tokens` and `max_completion_tokens` are two names for the same limit: the most tokens the model may generate. `max_completion_tokens` is OpenAI's newer name; vLLM accepts both and obeys `max_completion_tokens` when both are set. The guard reads the one vLLM would obey, caps it at 512 (missing or null becomes 512), writes it to `max_tokens` and removes `max_completion_tokens`. A limit that is too high is never rejected. The cleaned request is what the rest of the gateway sees and what the worker receives, so admission and the worker always use the same number.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Measure prompt length | Characters (8,000) | Tokens | The guard runs before the tokenizer and should cost nothing. 8,000 characters is roughly 2,000 tokens, about TinyLlama's 2,048-token window. Admission counts real tokens later and enforces the exact window (`too_long_for_model`). The window holds prompt and output together, so with the default `max_tokens` of 512, a prompt over 1,536 tokens (about 6,000 characters) is refused by admission first. |
| Too-high `max_tokens` | Cap at 512 (as hers does) | Reject | A client asking for 4,000 tokens still gets an answer (if its prompt fits in the rest of the window). 512 keeps one request's KV use and run time bounded. |
| Missing `max_tokens` | Default to 512 (as hers does) | Use vLLM's default | vLLM would allow generating up to the rest of the context window, so admission couldn't know how much KV the request will hold. |
| Both output limits set | `max_completion_tokens` wins | The smaller one | That is what vLLM does, so the client gets the limit it meant. The 512 cap makes it safe either way. Without this, a small `max_tokens` would pass the cap while the worker obeyed a large `max_completion_tokens`, and admission would count the wrong amount of KV. |
| Several answers (`n` above 1) | Reject | Count `n` times the KV, tokens and time | Each answer holds its own output in the KV cache, so `n: 8` needs about 8 times what admission counts. Counting it would touch admission, the line and the time estimate, and the app needs one answer per request. |
| Streaming | Reject for now | Pass through | The gateway reads the whole answer before returning it. Passing `stream: true` would break clients silently. Removed once the gateway streams. |
| Model check | One served model | Her allowlist | We serve one model. Overflow sends some requests to a second, under its own name ([06](06-overflow.md)). |

## Changes from hers

- Text only: no vision checks.
- One served model instead of an allowlist.
- Only `messages`: no `prompt` field and no `max_new_tokens` alias.
- No tenant field added to the request (hers sets `tenant` to `lab`). Ours comes from the `X-Tenant` header in admission.
- New checks: `no_messages`, `stream_not_supported` until the gateway streams, and `n_not_supported`.
- Hers reads only `max_tokens`; ours also reads `max_completion_tokens` and keeps one limit.

## Known gaps

- `message_text()` joins only the message text. vLLM also adds the chat template's role markers, so the true prompt is a little longer than what the guard measures. Admission's token count includes them.
- Message roles aren't checked.
- Other request fields pass through unchecked. None of them makes a worker hold more KV than admission counts, but some are refused by vLLM only after admission has charged the tenant: more than 20 `top_logprobs` or `prompt_logprobs` (vLLM's default `--max-logprobs`; `-1` means the whole vocabulary, so it is refused too), and `priority` unless the workers use priority scheduling. Left open until experiment 5 says which logprobs it needs.
- The prompt vLLM builds can differ a little from the one admission counts. Admission uses TinyLlama's own chat template; a request can send `add_special_tokens`, `add_generation_prompt`, `continue_final_message`, `chat_template_kwargs`, `tools` or `documents`, which change the prompt only slightly or not at all with TinyLlama's template. A `chat_template` in the request is ignored, because vLLM ignores it unless the server runs with `--trust-request-chat-template`. vLLM still refuses anything over the model's window. A list of allowed fields would close this.

## Tests

`tests/test_guard.py`: one test per rule, plus the default, the cap, null `max_tokens`, OpenAI-style text parts, and `max_completion_tokens` (winning in both directions, capped and removed, null falling back to `max_tokens`, bad values). In `tests/test_gateway.py`, `test_rejected_request_never_reaches_worker` and `test_several_answers_never_reach_worker` prove a guard rejection never reaches a worker, `test_worker_gets_one_capped_output_limit` checks what the worker receives, and `test_infinite_max_tokens_is_a_400_not_a_crash` sends JSON `Infinity`.
