# 04 Routing

`control/routing.py`. Chooses which worker gets the request (`pick()`), and keeps each worker's load numbers current (`poll()`, `scrape()`). The priority queue calls `pick()` when it is ready to send a request, offering only workers with a free slot ([05 Priority queue](05-priority-queue.md)).

The load score is the instructor's Class 6 `score_load()` (`gateway/signals.py`). Reading `/metrics` is adapted from her `parse_vllm_metrics()` (`router/pools.py`).

## How a worker is picked

1. Keep workers that are ready (`ready()`): their last reading is at most 5 s old (`fresh()`) and they are warm ([07 Warmup](07-warmup.md)). If none, return no worker; the request keeps waiting.
2. Rank them by load, lowest first: (requests ÷ 256) + KV usage. Requests is vLLM's waiting + running, or the gateway's own count of requests sent and not yet answered (`in_flight`), whichever is larger.
3. Keep the ones that pass admission's worker rules (`check_worker()`).
4. **Near ties are random.** Among those, every worker within 0.01 of the best score is equally likely (`TIE_MARGIN`; 0.01 is one point of KV usage, or about 2 to 3 requests).
5. If none passes, return the least-loaded anyway, so the caller can see which rule failed. The queue then leaves the request waiting.

**Why random near ties.** KV usage is up to a second old and moves a point or two between readings, so a smaller gap says nothing about which worker is really less busy. Always taking the first would send every such request to `worker-0`. The cost: during a burst the two workers can drift up to 0.01 apart (2 to 3 requests) before `in_flight` forces the next one to the other worker.

**256** is vLLM 0.13's default `max_num_seqs` (how many requests run in one batch) on GPUs under 70 GB, such as our A10G. Hers is 8, her lab's setting. Change it if we start vLLM with `--max-num-seqs`.

## Keeping numbers current

A background task reads every worker's `/metrics` at the same time, then pauses 1 s, then repeats. A read times out after 2 s, so a round takes 1 to 3 s. It reads three gauges:

vLLM writes one line (series) per engine. A worker normally runs one engine, so one line per gauge.

| vLLM metric | Our field | If there are several lines |
|---|---|---|
| `vllm:num_requests_waiting` | `waiting` | added up |
| `vllm:num_requests_running` | `running` | added up |
| `vllm:kv_cache_usage_perc` | `kv_usage` (0 to 1) | highest kept |

The same read keeps vLLM's time-to-first-token histogram (`vllm:time_to_first_token_seconds`: its bucket counts and sum, added up over series) for the ramp ([08 Ramp](08-ramp.md)). Routing doesn't use them, and a worker without the histogram still gets numbers.

A worker has no numbers, and gets no traffic, when:

- its `/metrics` read fails, returns an error status, or is missing one of the three gauges (for example, vLLM is still starting);
- a gauge has no finite value (NaN or infinite lines are skipped, and the rest still count);
- a request to it fails to connect (refused, or not accepted in 30 s). It's back after its next good read, within about a second.

An unexpected error in one read is logged and treated as a failed read, so the poller keeps running.

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Policy | Least-loaded | Round-robin | Round-robin ignores load. One long generation would get the same share of new requests as an idle worker. |
| | | Her power of two choices (sample two at random, take the better) | With two workers it samples both every time, so it is least-loaded. Its other benefit is avoiding herding: several router copies reading the same stale numbers all pile onto the worker that looks idle. That doesn't apply: we run one gateway. |
| | | Prefix-aware (route to the worker that has the prompt cached) | Needs to know what each worker has cached. Worth it only if the RAG app's prompts share long prefixes; decided after measuring them. |
| Load score | Her `score_load()` | Our own | It mixes batch use and KV use, the two limits a vLLM worker hits. Keeps us comparable to her lab. |
| Between readings | Also count `in_flight` | Readings only | Requests arrive faster than once a second. Without it, every request in a burst sees the same idle reading. |
| Near ties | Random among workers within 0.01 of the best | First in `WORKER_URLS` (our first version) | Gaps that small are within the noise of a stale reading; a fixed order biases every close call toward `worker-0`. |
| Worker that fails a rule | Skip it if the other can take the request | Her rule: drop workers with KV over 80% | Uses admission's own rules, so routing and admission can't disagree about what "too busy" means. |
| Several engine lines | Add up counts, keep highest KV | Hers: keep the first line | Correct if vLLM ever runs more than one engine per worker. |
| Metric names | `kv_cache_usage_perc` only, as 0 to 1 | Her `gpu_cache_usage_perc` fallback and percent rescaling | vLLM 0.13, the version on our box, exports only the new name, as a fraction. |
| Down worker | No numbers until the next good read | Hers: marked unhealthy | Same effect, one less state to track. |

## Known gaps

- **`in_flight` is a weak correction.** Each request adds 1/256 to the score, while KV usage stays at its last reading. So it spreads a burst only when the two workers' scores are close: a worker reading 3% less KV still takes about the first 6 requests of a burst, until the gap is inside the 0.01 tie margin. The queue's slot cap (16 per worker) is the hard limit.
- **A worker that accepts connections but hangs** keeps getting traffic until its `/metrics` read fails too. Its requests end in `504 worker_timeout` after 600 s.
- **Not yet run against real vLLM.** The parser is tested on text shaped like vLLM 0.13's `/metrics`, and the metric names were checked against vLLM 0.13's source.

## Tests

`tests/test_routing.py`: parsing (adding up series, junk lines, NaN and infinity), the load score, `in_flight`, picking, near ties offered together and a clear gap not, ties only among workers that pass the rules, both workers really chosen over many picks, skipping stale or failing workers, scrape results and the poller surviving a bad read. Every other test pins the random choice to the least-loaded worker (`tests/conftest.py`), so results repeat. `tests/test_gateway.py`: least-loaded through the gateway, a worker without numbers getting no traffic, `503 no_signal` when none has numbers, a burst spreading across both workers, and a failed connection taking a worker out until its next read. Turning `in_flight` off (tried by hand) makes three of these fail.

To see it live, see the main [README](../README.md).
