# 08 Ramp

`control/ramp.py`, `Ramp`, started by `control/gateway.py` (`lifespan()`). Warmup decides when a worker may get traffic; the ramp decides how much. A worker that has just come back starts with 4 slots in the priority line (4 requests at a time) instead of the full 16, and gets more only while its time to first token holds. This answers the assignment's Part 5 question: "After a worker returns: slam it at 100%, or ramp while p99 holds?" We ramp.

Nothing like it is in the instructor's code. The idea is slow start, as in load balancers and in TCP: start small, grow while the measurements stay good, back off when they don't, and grow only when the current limit was actually in use.

## Why not slam it

A worker that has just turned warm has run only warmup's practice requests: a few at a time, 16 output tokens each. With the full 16 slots, the line hands it 16 user requests the moment it is ready, usually the oldest and most urgent in line, since the line had been waiting. If anything is still slow (a batch size it hasn't run, the prefix cache still empty for the app's documents), those 16 requests pay for it, and so does the time-to-first-token number we quote. Ramping costs some capacity for a little over 20 seconds after each return: more requests wait in our line, and interactive ones that wait over 2 s may go to the paid fallback when overflow is on.

## How it works

1. **Start small.** Every worker starts with 4 slots. One that has been out of `ready()` (fresh numbers and warm) for more than 5 s is set back to 4 while it is still away. A single missed `/metrics` reading (1 to 2 s) doesn't count. The cut happens while it is away, not when it returns, because the line sends to a worker the moment warmup marks it warm, before the ramp's next check. The ramp starts when the worker is ready. A worker whose histogram counts go down (vLLM restarted, however quickly) starts again too.
2. **Measure.** vLLM's `/metrics` has a histogram of time to first token, `vllm:time_to_first_token_seconds`, timed from when vLLM receives the request, so vLLM's own queue counts. The gateway already reads `/metrics` every second; it now also keeps this histogram's bucket counts and its sum (`routing.parse_histogram()`). A step is what the histogram added over at least 10 s (`RAMP_STEP_S`) and at least 20 first tokens. From it come p95 (read from the buckets) and the mean (exact, from the sum).
3. **Open each step cleanly.** A step opens only once the worker has no more requests in flight than its slots, and from a `/metrics` reading taken after that. So a step measures its own limit, not requests sent under the old one after a halving, a backlog the worker returned with, or warmup's last practice requests.
4. **Decide once per step,** and only if all the worker's slots were in use at some point in the step. Otherwise the step said nothing about the limit (outcome `unused`), and a new one starts. The first step that counts sets the baseline: p95 and mean at 4 slots. After that:
   - **holds** when p95 or the mean is at most 1.5 times its baseline, or at most 50 ms above it: double the slots;
   - **worse** when both fail: halve them, but not below 4.
5. **Done.** When the slots reach 16 the ramp is over: the worker gets the line's normal limit, and the ramp only watches for a restart. After 8 decisions (steps where every slot was in use) without getting there, the ramp stops at the most slots whose latest decision held (4 if none did), shows `capped` in `/stats`, and stays there until the worker next comes back. A worker whose `/metrics` has no histogram can't be measured: after 3 step lengths (30 s) without one, it gets the full limit, also flagged `capped`.

With steady traffic and nothing wrong, that is 4 slots, then 8 after about 10 s, then 16 after a little over 20 s (each step also waits a second or two for a check and a fresh reading).

## Decisions

| Decision | Chosen | Not chosen | Why |
|---|---|---|---|
| Slam or ramp | Ramp: 4, 8, 16 slots | Full 16 slots at once | Her rubric. A just-warm worker has only run a few small requests at a time; the line would hand it its 16 most urgent requests at once |
| What "holds" is measured on | vLLM's time-to-first-token histogram, read with the other `/metrics` numbers | Timing first tokens in the gateway | The gateway doesn't stream user requests yet, so it never sees the first token. vLLM's number includes vLLM's own queue, which is where an overloaded worker shows it. It is also the number a Grafana panel will use (her Class 7 `observability/dashboards.py` plots its p95) |
| Which numbers | p95, with the mean as a check | p99, as the question says | A step has 20 or more first tokens, and the p99 of 20 numbers is just the largest one. p99 is still the number to quote for the SLO over a whole run. The mean is exact where p95 is read from coarse buckets (below) |
| When is it worse | Both p95 and the mean over 1.5 times the baseline and over 50 ms above it | p95 alone | A change that crosses a bucket edge makes p95 jump: 95 to 105 ms reads as 99 to 242.5 ms. The exact mean shows it barely moved. Requiring both stops that from halving a healthy worker, while real queueing raises both |
| Compared with what | The worker's own numbers at 4 slots | A fixed SLO target, or the other worker | No SLO target is measured yet (Part 1), and time to first token depends on prompt length; the worker's own baseline adapts. The other worker isn't always there to compare with: after a gateway restart both are ramping |
| When to decide | Only when every slot was in use at some point in the step | Every step | A limit nobody reached can't show whether it holds. Doubling an unused limit would let a later burst slam the worker anyway. TCP's slow start has the same rule |
| Too many steps | Stop at the most slots whose latest decision held, flagged `capped` | Full limit anyway; or keep trying forever; or the most slots that ever held | Going full right after a "worse" step is the slam the ramp exists to prevent. A count that held once and failed later can't be trusted. Staying where it last held keeps the slow worker from hurting more requests; the flag is for an alert, since the worker is now short of capacity |
| No histogram | Full limit after 30 s, flagged | Stay at 4 slots | Without the histogram nothing can be measured, and 4 of 16 slots forever would quietly cost three quarters of the worker |
| How to notice a return | More than 5 s out of `ready()`, or histogram counts going down | Every time it reappears | A single missed `/metrics` reading would otherwise cut a busy worker to 4 slots. A real restart takes far longer, and warmup marks it cold after 10 s. Counts going down catch a restart too quick for either |

## Reading p95 from vLLM's buckets

vLLM 0.13 counts first tokens in buckets with upper bounds 1, 5, 10, 20, 40, 60, 80, 100, 250, 500 and 750 ms, 1 s, 2.5 s and on up. p95 is found the way Prometheus's `histogram_quantile()` does it: find the bucket the 95th percentile falls in, then interpolate linearly inside it. Above 100 ms the buckets are wide, so the number can be off by up to the bucket's width: 150 ms in the 100 to 250 ms bucket, 250 ms above that, 1.5 s between 1 and 2.5 s. In the live run below, every first token took 200 ms and p95 read as 242.5 ms. A small change across an edge can double the reading, which is why "worse" also needs the exact mean to fail.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `RAMP` | `1` | `0`, `false`, `no` or `off` (any case) turns the ramp off: every worker gets the full limit at once |
| `RAMP_START_SLOTS` | `4` | Slots a returning worker starts with (at least 1). 4 is what warmup already ran at once. At or above `MAX_IN_FLIGHT` there is nothing to ramp |
| `RAMP_STEP_S` | `10` | Shortest step, in seconds (a finite number above 0) |

The full limit is `MAX_IN_FLIGHT` (16). Startup fails on a bad value, before the tokenizer loads.

`GET /stats` has a `ramp` section: the full limit, and for each worker its state (`waiting`, `ramping`, `full`, `capped`, `off`), its slots now, its baseline p95 and mean, its last 10 steps (slots, p95, mean, first tokens counted, outcome), whether it was capped, how many times it has ramped, and why the current step hasn't decided yet (`note`). A worker cut while away shows `waiting` but keeps its last steps and `capped` flag until its next ramp starts.

## Known gaps

- **Run only against the fake workers.** The 1.5x and 50 ms are guesses until we see how real vLLM's time to first token moves from 4 to 8 to 16 requests on our GPU.
- **Coarse buckets,** as above. The mean check stops false halvings, but a real 1.5x rise can still read as holding.
- **The steps measure only while traffic fills the slots.** With light traffic a worker can stay at 4 slots for a long time; that is harmless, since the light traffic fits, and the first burst fills it and moves the ramp on.
- **After the ramp, nothing watches the speed.** A worker that gets slow later, without restarting, keeps its 16 slots; a capped worker keeps its slots until it comes back. Both are for alerts (Part 8), or a later always-on limiter.
- **A request already in flight when a step opens** still counts in that step if its first token comes later. After a halving the step waits until in-flight requests fit the new limit, so at most that many carry over.
- **A restart quicker than 5 s** is seen in the histogram counts, but only at the next ramp check: for up to a second the worker can get its full slots. vLLM can't restart that fast; the fake worker can.
- **`/stats` keeps only the last ramp per worker,** and everything resets when the gateway restarts, which ramps both workers again.
- **No test starts the real `lifespan()`** (it downloads the tokenizer), so the ramp's background task is checked only by the live run.

## Tests

`tests/test_ramp.py`:
- **Reading the histogram:** bucket counts and sum added up over vLLM's per-engine series, `+Inf` required, `le` not confused with another label ending in `le`; a failed `/metrics` read clears it; the fake worker's histogram is read; counts or sum going down are a restart.
- **The numbers:** p95 interpolated inside its bucket, as Prometheus does; past the last bucket it is that bucket's bound; the mean from the sum; the 1.5x and 50 ms rule.
- **The ramp:** 4, then 8 after the baseline step, then full, after which slowness alone changes nothing; worse halves, never below 4; a bucket-edge jump in p95 with a steady mean holds; it waits for a full step and for 20 first tokens; unused slots decide nothing; capped at the most slots whose latest decision held, not at one that failed later; no histogram gives full slots after 3 steps, flagged; each worker ramps on its own.
- **When a step opens:** after a halving, and when a worker returns with requests in flight, the step waits until they fit; a step opens only from a reading taken after that.
- **Coming back:** a cold worker is already at 4 slots before it is ready; a worker warmed between two ramp checks gets only 4 requests from the line; a 2 s blip keeps its slots, more than 5 s away starts the ramp again (also when the ramp saw it leave but no check ran while it was away); a quick restart shows in the histogram, also in the middle of a step; a capped worker ramps again when it comes back.
- **Settings, the line, the gateway:** off and a start at the full limit both mean full slots; defaults, overrides and bad values (including an infinite step); the line sends only as many requests as the slots allow and records the peak; `/stats` shows the ramp off and on.

A check that broke each rule in turn failed a test every time (26 of 26): the line ignoring the slots, the peak not recorded, slots not cut before a worker is ready, not cut while away, a blip restarting the ramp, a quick restart missed, every step holding, p95 alone deciding, no floor on halving, unused slots counting, no cap, the cap going full, the cap ignoring what held, the cap trusting a count that failed later, no wait for in-flight requests, a step opening from an old reading, falling counts not spotted, no interpolation, the 20-sample minimum ignored, a missing histogram keeping 4 slots, engines overwriting each other, a loose `le` match, a failed read keeping old counts, the step length ignored, no 50 ms floor, and an infinite step allowed.

## A live run

On the Mac: two fake workers that each take 0.2 s per request (`MOCK_DELAY_S=0.2`), the gateway with `RAMP_STEP_S=2` so it runs in seconds, and 40 clients sending requests without pause, spread over 60 tenants so none runs out of budget (a local script, not in the repo). From the final code (p95 / mean, first tokens counted):

- **Start:** both workers began at 4 slots. Each went 4 slots, 242.5 / 200 ms over 40 (baseline); 8 slots, 242.5 / 200 ms over 80 (holds); then full, within 10 s of the load starting.
- **Away and back:** worker-1 was stopped. Warmup marked it cold after 10 s, and the ramp set it back to 4 slots while it was still away. It was restarted with `MOCK_LOAD_S=0.1`, so each request waits 0.1 s more for every request already running: 0.5 s at 4 slots, 0.9 s at 8.
- **Worse, then capped:** baseline 487.5 / 500 ms at 4 slots; 987.5 / about 900 ms at 8, worse, back to 4. After each halving the step waited for a fresh reading, and 4 held again at 487.5 / 500 ms. 8 was worse every time. After 8 decisions the ramp stopped at 4 slots, `capped`, instead of giving the slow worker all 16.

Earlier versions of the same run found two bugs, both fixed and covered by tests above:
- **A slam at return.** The slots were cut when the worker returned, not while it was away, and the line sent it 16 requests in the second before the ramp looked. Its "4-slot" baseline read 963.7 ms, the time at 16.
- **Old requests in the new step.** Each step after a halving read worse at 4 slots (947.9 and 937.5 ms), because requests sent under 8 slots got their first tokens inside it. That came from opening steps on a reading taken before the halving's requests had drained.

The review found the rest: capping straight to full right after a "worse" step, bucket-edge jumps halving a healthy worker, and a worker without the histogram stuck at 4 slots.
