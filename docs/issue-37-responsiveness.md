# Issue #37 — Legacy runtime responsiveness

[Issue #37](https://github.com/dhar174/DeskBuddy/issues/37) follows the
[Issue #6 acceptance audit](issue-6-final-acceptance-audit.md). The baseline is
`fb5f2c9db5e36de2cbf5884fec7f539a30dd5681`.

See the [follow-up qualification](#follow-up-cancellation-and-responsiveness-qualification)
for the latest measured results. See the [BorgBrain stress-test context](#borgbrain-contended-host-stress-test)
and the [deferred controlled rerun plan](#controlled-borgbrain-requalification-plan).

## Operation inventory

The desktop loop acknowledges a transcript, generates one reply, and hands it
to robot transport before accepting the next transcript. The robot adapters
run capture, background motion, and authenticated RPC on their server loops.

| Retained path | Baseline blocking operation or existing boundary | Owner after #37 |
| --- | --- | --- |
| Desktop Fast, Small, Medium, and Large local replies | Tokenization, tensor transfers, model generation and decoding run inside async functions. Medium and Large also assemble conversation context. | Desktop worker owns each synchronous model stage. The turn stays on the event loop. |
| Desktop OpenAI Medium normal reply and early-answer rewording | Synchronous ChatCompletion calls use the legacy SDK and nonlocal message history. | Desktop worker calls the SDK with private request inputs. The loop publishes eligible history and replies. |
| Question, visual, personal, and follow-up classification | Classifier model/tokenizer calls, zero-shot NLI, or synchronous legacy Completion for cloud visual detection. | Desktop worker serializes the shared classifier resources and SDK calls. |
| Local and cloud clarification | Question generation tokenizes, generates, and decodes locally or calls ChatCompletion. | The desktop worker generates the clarification. The loop owns reply routing and any nonlocal history update. |
| Memory lookup | Atomic question-bank read is already offloaded. Embedding tokenization, model movement/forward pass, pooling, and similarity ranking run on the loop. | Preserve the bank boundary. The desktop worker owns the complete embedding search. |
| Conversation context and summary | spaCy entity extraction, summary generation, topic vectorization, and topic inference run on the loop. | Desktop worker. The loop owns turn entities and history. |
| History exports and question-bank writes | Large history summary append and verbatim overwrite perform synchronous file I/O. The question bank uses a locked, atomic offload from [PR #40](https://github.com/dhar174/DeskBuddy/pull/40). | Desktop worker writes eligible history exports in order. Bank operations keep the existing offload, lock, and recovery. |
| Visual answer | An existing offload serializes the camera, lazy processor/model cache, and inference with the vision lock. | Retain the offload, lock, complete-cache publication, and recoverable fallbacks. The originating turn controls answer delivery. |
| Robot root `buddy1`, Windows `buddy1`, Windows `buddy2` | PyAudio stream reads, PCM processing, and Whisper block the server loop. Windows `buddy2` threads only its WAV write and awaits a synchronous input-path lookup. | Each running adapter owns one capture-to-Whisper worker. Its server loop owns recording flags and transcript publication. |
| Robot idle and physical operations | Disabled motion can spin in Windows `buddy2`. The `HardwareExecutor` already owns serialized physical driver operations. | Idle loops yield. The existing hardware executor handles driver uncertainty and rejects conflicts while a physical action is unresolved. |

The [desktop entry point](../start_bot.py), [conversation code](../BotCortex.py),
[classifiers](../helpers.py), and [robot adapters](../buddy1.py) are source-only
legacy entry points. Cold model loading and the GUI chooser precede desktop
readiness. The Large startup warmup uses the same desktop generation boundary.
Robot readiness likewise follows the existing startup setup. Root `buddy1`
runs its synchronous Picoh initialization during startup, and Windows
`buddy1` retains the existing vendor setup during import.
The portable package bootstrap and one-shot cloud diagnostic have their own
entry points.

## Ownership and cancellation

The worker admits one synchronous call and one waiting caller. A cancelled
waiter never calls the dependency. If execution has started, the worker tracks
the actual completion and rejects new conflicting activity until the resource
is released. An already waiting caller can proceed after release if still live.
When the application shuts down, it closes admission, detaches pending results,
and can close transport while a synchronous call remains active. Python can
still wait for worker threads when the process exits.

Desktop state changes run on the event loop. The Large history export trigger
remains `count_index == 10`. The retained runtime does not increment that
counter automatically. When the trigger is reached, the summary append and verbatim
overwrite are authorized after an eligible generation result, in that order,
before speech. The loop consumes the checkpoint at authorization so a partly
completed export cannot cause a later turn to replay the summary append.
The initial turn retains its verbatim-only export. An authorized file write
can finish. Cancellation between the two writes can leave the summary file
ahead of the verbatim file. An abandoned inference cannot authorize an export
or send speech.

Each robot recording uses a private temporary WAV removed by the audio worker.
The adapter keeps its existing 44.1 kHz mono PCM and VAD settings, including
the longer silent-chunk threshold in Windows `buddy2`. Capture observes a
cooperative stop signal between reads and before Whisper. Once a native read
or Whisper is in progress, the worker may have to wait for it to return. The
loop drops the abandoned result before it can affect the transcript queue.
Physical commands use the existing `ExecutionOutcomeUnknown` contract with no
automatic replay. The capture prompt still waits for the adapter's physical
LED cue before starting a recording. An unresolved driver can defer a new
capture at that step while the server loop remains available for RPC and shutdown.

Provider migration, conversation-history policy, speech streaming, and robot
embodiment remain in [#8](https://github.com/dhar174/DeskBuddy/issues/8),
[#39](https://github.com/dhar174/DeskBuddy/issues/39),
[#10](https://github.com/dhar174/DeskBuddy/issues/10),
[#11](https://github.com/dhar174/DeskBuddy/issues/11), and
[#20](https://github.com/dhar174/DeskBuddy/issues/20). Coordinate retirement of
these legacy boundaries with [#7](https://github.com/dhar174/DeskBuddy/issues/7)
and trace integration with [#22](https://github.com/dhar174/DeskBuddy/issues/22).

## CPU-only comparison

The benchmark exercises production entry points with controlled synchronous
delays, temporary storage, and the authenticated loopback transport. Measure
scheduling lag, intervals between heartbeat samples, operation or turn duration,
and the timing and outcome of loopback probes. The repository's targets are
lag below 20 ms and zero blocked intervals above 50 ms. Gate 1 contracts use
event synchronization separately from these host-dependent timings.

Scheduling lag is the delay from a heartbeat's due time to its actual execution.
Heartbeat gaps use consecutive observed timestamps. Loopback results report both
scheduled-to-response time and transport round-trip time, so time spent waiting
for the loop to schedule a probe is visible. The desktop turn measurement ends at
speech handoff to a fake transport dependency. An independent authenticated
loopback connection probes responsiveness during that turn.

From the candidate checkout on Windows, use a detached baseline worktree and
the same runner for both targets. Repeat the sequence with Python 3.12.

```powershell
$candidate = (Get-Location).Path
$baseline = Join-Path (Split-Path $candidate -Parent) 'DeskBuddy-issue37-baseline'
git worktree add --detach $baseline fb5f2c9db5e36de2cbf5884fec7f539a30dd5681
$runner = Join-Path $candidate 'tests/support/measure_legacy_responsiveness.py'
$env:UV_PYTHON = '3.11'
$env:UV_PYTHON_DOWNLOADS = 'never'
uv sync --locked --group dev
uv run --no-sync python $runner --target-checkout $baseline --json-output (Join-Path $env:TEMP "deskbuddy-before-$env:UV_PYTHON.json") --warmups 3 --repetitions 20 --heartbeat-ms 5 --stall-ms 250 --watchdog-seconds 25
uv run --no-sync python $runner --target-checkout $candidate --json-output (Join-Path $env:TEMP "deskbuddy-after-$env:UV_PYTHON.json") --warmups 3 --repetitions 20 --heartbeat-ms 5 --stall-ms 250 --watchdog-seconds 25
```

Reuse the baseline worktree on the second Python version. Run the comparison
from an idle host and record any environmental load or timer outliers that
affect the reported measurements.

The recorded profiles used the same Windows 11 host, build 26340, AMD64,
with eight logical CPUs. The locked interpreters were CPython 3.11.0 and
3.12.2 with uv 0.9.26. The measured source revision was
`1b7f343263fecb759fa4c718cd2e007a8a606b55`. The Windows runner file had
SHA-256 `1d36f77bdd8e84f69d7a36e84009a55f17da7edc6b3a5718784ad93e9d534a15`.
The profiles shared lock SHA-256
`1075ff6fd201557d4ca4707a0db14be22748bcf31731a01722488ced81aa1731`.

Each profile uses three light warmups and 20 measured repetitions per case,
a 5 ms heartbeat, a 20 ms authenticated probe schedule under load, and a
25-second child watchdog. Sixteen workload cases each inject a 250 ms delay
at a production-facing fake dependency on each measured repetition.
Identical classifier fixtures send the generation cases down the same branches
at both revisions, with the delay inside the local model or cloud SDK call.
Additional recorder events have zero artificial delay in these profiles. The
calibration deliberately blocks the loop and is excluded from workload
threshold totals. Baseline Windows `buddy2` capture uses a labeled
awaitable-path shim after the driver-shaped path probe raises `TypeError`.
Its disabled motion case reaches the watchdog, so that baseline case has no
numeric idle comparison.

### Matched results

The tables use the 21 workload cases with numeric samples on both revisions.
Counts cover the recorded heartbeat or authenticated-probe windows. The
separate calibration and the unmatched Windows `buddy2` idle case are outside
the totals.

| CPython | Peak lag, ms | p99 lag, ms | Lag samples ≥20 ms | Heartbeat gaps >50 ms | p95 scheduled-to-response, ms | Missed authenticated probes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | 310.31 → 32.26 | 248.74 → 14.82 | 356 → 55 | 340 → 0 | 276.94 → 16.04 | 2,694 → 17 |
| 3.12.2 | 309.61 → 29.70 | 249.78 → 14.58 | 336 → 42 | 329 → 0 | 307.27 → 15.92 | 3,674 → 10 |

| Scenario | Python 3.11 p95 operation or turn time, ms | Python 3.12 p95 operation or turn time, ms |
| --- | ---: | ---: |
| Desktop local turn through speech handoff | 251.25 → 258.48 | 251.27 → 254.74 |
| Desktop cloud turn through speech handoff | 251.29 → 258.64 | 251.41 → 262.03 |
| Root `buddy1` capture through transcript | 590.80 → 588.39 | 599.89 → 578.43 |
| Windows `buddy1` capture through transcript | 591.07 → 584.01 | 588.80 → 589.96 |
| Windows `buddy2` capture through transcript | 774.05 → 681.28 | 778.34 → 670.30 |

Both candidate runs recorded zero heartbeat gaps above 50 ms across all
22 workload cases. The longest gaps were 49.57 ms on Python 3.11 and
46.65 ms on Python 3.12. Candidate p99 lag came in below 20 ms on both
interpreters. Individual samples still exceeded 20 ms, so the strict
per-sample lag target was missed. Candidate authenticated probes recorded
zero timeouts and zero errors. The paired Python 3.11 baseline had nine
probe timeouts. An earlier Python 3.11 baseline attempt exceeded the
watchdog in the standalone Windows `buddy2` RPC control. The table uses the
complete rerun with the same settings. In the separate Windows `buddy2` idle case,
the candidate completed the measurement on both interpreters and recorded
no gaps over 50 ms.

## Contract verification

| Platform | CPython | Result on the measured source revision |
| --- | --- | --- |
| Windows, locked local environments | 3.11.0 and 3.12.2 | 648 passed on each |
| Ubuntu 24.04, GitHub Actions | 3.11.18 and 3.12.16 | 648 passed on each |

Both matrices passed lock consistency, Ruff lint and formatting, and mypy.
The contracts use gated fakes and authenticated localhost transport to verify
polling and shutdown while blocking work is active, admission cancellation,
late result suppression, and subsequent turn recovery. They also exercise
transport uncertainty without replay. [Hosted source revision checks](https://github.com/dhar174/DeskBuddy/actions/runs/44485774940)

## Cancellation fixes and independent requalification

The corrected source is `31bf100a1f5d65d4deb75acfd1fb1df1bedbd55e`.
The comparison uses the independent review's pinned source
`b7faf381e10bf7c3d6ea480b784b1a16c2239c48`. The runtime code in that
revision matches the historical measurement revision `1b7f343`.

The audio delivery boundary gathers its stop waiter and propagates parent
cancellation before delivering a result. The robot workflows check for pending
cancellation after the LED cues and before capture, publication and speech.
The hardware executor still owns any unresolved physical operation until its
driver returns. A listener requires a key release and fresh press after an
uncertain attempt or a busy audio worker rejects capture.

Capture tracks the signed chunk extrema and global peak as audio arrives.
The final multiplier determines which chunks can contain the trimming boundaries.
The worker locates the exact qualifying samples, normalizes the retained range,
and applies the original padding. The PCM tests compare WAV headers and frame
bytes with a frozen reference, including negative full-scale samples and quiet
nonzero backgrounds.

### Matched qualification results

The Windows build 26340 run completed 84 standard trials, eight diagnostics
and two full candidate profiles. The trial controller recorded zero failed
attempts. The pooled standard results below use **reviewed → corrected** values.

| CPython | Heartbeats | Lag ≥20 ms | Lag ≥20 ms per 1,000 | p99 lag, ms | Max lag, ms | Gaps >50 ms | Max interval, ms | Probe p95 due-to-response, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | 35,386 → 35,050 | 116 → 123 | 3.28 → 3.51 | 15.21 → 15.15 | 69.99 → 105.06 | 12 → 21 | 87.17 → 126.26 | 17.09 → 17.06 |
| 3.12.2 | 35,105 → 34,795 | 154 → 70 | 4.39 → 2.01 | 15.47 → 15.05 | 97.09 → 115.87 | 24 → 10 | 101.61 → 120.81 | 16.40 → 16.29 |

The corrected standard trials recorded 193 heartbeats at or above 20 ms and
31 intervals above 50 ms. Both strict criteria remain unmet. The corrected
standard trials recorded 19,859 successful authenticated probes and zero
unsuccessful probes. Twenty-four of those responses arrived inside intervals
above 50 ms.

| CPython | Adapter | Median post-termination processing, ms | Late 25 ms windows | Lag ≥20 ms per 1,000 | p95 capture turn, ms | Probe p95 due-to-response, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | Root `buddy1` | 8.47 → 0.22 | 0/69 → 2/69 | 2.51 → 2.55 | 629.65 → 602.98 | 17.01 → 16.17 |
| 3.11.0 | Windows `buddy1` | 9.49 → 0.23 | 5/69 → 2/69 | 2.63 → 5.09 | 632.59 → 627.72 | 18.32 → 20.34 |
| 3.11.0 | Windows `buddy2` | 22.06 → 0.27 | 20/69 → 1/69 | 6.59 → 3.80 | 734.21 → 737.24 | 19.66 → 19.92 |
| 3.12.2 | Root `buddy1` | 8.55 → 0.24 | 2/69 → 1/69 | 2.54 → 1.22 | 621.36 → 621.49 | 16.37 → 16.15 |
| 3.12.2 | Windows `buddy1` | 8.54 → 0.24 | 2/69 → 1/69 | 2.14 → 1.90 | 615.94 → 618.22 | 16.09 → 16.23 |
| 3.12.2 | Windows `buddy2` | 22.12 → 0.27 | 25/69 → 3/69 | 5.92 → 2.78 | 707.84 → 719.44 | 17.59 → 16.57 |

Processing spans run from audio termination through padding. A fully observed
25 ms window is late if an overlapping heartbeat interval ends with a
scheduling error at or above 20 ms. Windows `buddy2` met both requested PCM
improvement measures on both interpreters. Its overall p95 capture turn was
3.03 ms longer on Python 3.11 and 11.60 ms longer on Python 3.12.

Windows `buddy1` on Python 3.11 recorded a higher normalized late rate in all
three matched pairs and 12 corrected gaps above 50 ms, up from two. Seven of
the 12 overlapped the asynchronous `picoh_wait`, three overlapped fake Whisper,
and two overlapped audio capture. One of those two also overlapped PCM
postprocessing. Eight authenticated probe responses arrived within the 12 gaps.
The Windows `buddy1` p95 probe timing worsened in two of three pairs on that
interpreter. Its pooled p95 turn improved despite taking longer in two
individual pairs. On Python 3.12, normalized lag fell for both `buddy1`
adapters, and the pooled turn and probe changes were small. Timing varied by
trial and workload. The interval correlations leave the cause of the
Windows `buddy1` timing regression unresolved.

### Timing controls

The values below count callbacks at or above 20 ms over all callbacks in each
control. The sleeping controls each have three trials per cell. Clock alignment
and PCM isolation each have one trial per cell.

| CPython | Source | Heartbeat alone | Authenticated sleeper | Clock alignment | PCM isolation |
| --- | --- | ---: | ---: | ---: | ---: |
| 3.11.0 | Reviewed | 0/1,396 | 7/3,506 | 0/612 | 6/2,821 |
| 3.11.0 | Corrected | 7/1,389 | 10/3,508 | 0/595 | 7/2,772 |
| 3.12.2 | Reviewed | 51/1,363 | 6/3,496 | 0/550 | 3/2,773 |
| 3.12.2 | Corrected | 7/1,399 | 5/3,519 | 0/547 | 5/2,779 |

The clock-alignment trials produced zero early callbacks and zero gaps above
50 ms. With the stock clock, the corrected standard trials recorded 30,122
early callbacks on Python 3.11 and 29,589 on Python 3.12. A jump from an
early callback to one at least 20 ms late occurred 3.75 and 1.93 times per
1,000 early callbacks, respectively. Sleeping controls and precomputed PCM
still produced misses with the stock clock. All observed misses remain in
their corresponding totals. The run did not monitor background host activity.

### Original full candidate benchmark rerun

This table compares the documented historical candidate with the corrected
candidate across the same 21 matched workload scenarios. Historical raw
timestamp arrays were unavailable.

| CPython | Lag ≥20 ms | Gaps >50 ms | p99 lag, ms | Peak lag, ms | Probe p95 due-to-response, ms | Skipped probes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | 55 → 76 | 0 → 4 | 14.82 → 15.01 | 32.26 → 121.57 | 16.04 → 16.60 | 17 → 48 |
| 3.12.2 | 42 → 43 | 0 → 3 | 14.58 → 14.59 | 29.70 → 91.81 | 15.92 → 16.04 | 10 → 30 |

| Scenario | Python 3.11 p95, ms | Python 3.12 p95, ms |
| --- | ---: | ---: |
| Desktop local turn through speech handoff | 258.48 → 262.33 | 254.74 → 264.50 |
| Desktop cloud turn through speech handoff | 258.64 → 259.57 | 262.03 → 266.26 |
| Root `buddy1` capture through transcript | 588.39 → 634.38 | 578.43 → 604.95 |
| Windows `buddy1` capture through transcript | 584.01 → 589.00 | 589.96 → 669.03 |
| Windows `buddy2` capture through transcript | 681.28 → 682.03 | 670.30 → 656.13 |

The separate Windows `buddy2` idle case recorded two and one lag misses on
Python 3.11 and 3.12, respectively, and zero gaps above 50 ms. Each calibration
recorded 20 deliberate gaps above 50 ms. The matched totals exclude both
of these cases. The matched corrected runs recorded zero probe errors and
zero probe timeouts.

### Regression receipts and merge recommendation

Each locked interpreter passed 213 reviewed tests, 76 new regressions and
the complete 724-test CPU Gate 1 suite. Lock consistency, Ruff lint and format,
mypy and syntax checks for the three adapters passed. The eight original
delivery regression failures reproduced on the pinned head on both interpreters.
The corrected deterministic cancellation cases passed with dedicated worker
threads and with the default executor. The tests verify transcript and reply
state, physical operation accounting, and successful work after abandonment.

The recommendation at the time was to hold the merge. The cancellation fixes and Windows `buddy2` PCM
improvement passed their checks and both strict heartbeat criteria remain unmet.
These measurements use CPU fakes and authenticated localhost. The byte-level
equivalence tests include noisy PCM, while the timing trials use fixed synthetic
audio. Physical-device and live-model responsiveness remain unqualified.

The external evidence directory is named for the corrected source SHA and
contains the raw timestamps, trial order, exit receipts, stage distributions,
signed-error and probe analysis, and the preserved original review archive.
Verify its files against `checksums.sha256`.

### Reproduction

Use clean, detached checkouts of both source commits and two locked core/dev
environments with CPython 3.11.0 and 3.12.2. Run the commands from the PR checkout
that contains the qualification runner. In PowerShell, set the checkout,
environment, evidence parent and original review archive paths for your host.
The evidence directory's last component must be the corrected source SHA.

```powershell
$correctedSha = '31bf100a1f5d65d4deb75acfd1fb1df1bedbd55e'
$reviewedSha = 'b7faf381e10bf7c3d6ea480b784b1a16c2239c48'
git worktree add --detach $reviewedCheckout $reviewedSha
git worktree add --detach $correctedCheckout $correctedSha
$env:UV_PYTHON_DOWNLOADS = 'never'
$env:UV_PROJECT_ENVIRONMENT = $env311
uv sync --locked --group dev --python 3.11.0
$env:UV_PROJECT_ENVIRONMENT = $env312
uv sync --locked --group dev --python 3.12.2
$python311 = Join-Path $env311 'Scripts/python.exe'
$python312 = Join-Path $env312 'Scripts/python.exe'
$evidence = Join-Path $evidenceParent $correctedSha
$archivedReview = Join-Path $evidence 'original-review'
New-Item -ItemType Directory -Path $archivedReview -Force
Copy-Item -LiteralPath $originalReviewArchive -Destination $archivedReview
$reviewHash = (Get-FileHash (Join-Path $archivedReview 'PR42-b7faf381-evidence.zip')).Hash
if ($reviewHash -ne '21eeabd6639c99fdd4506841cda1a87af6709f47b4dfd22946bd5cfdbbbed9dc') { throw 'Review archive checksum mismatch' }
& $python312 tests/support/issue37_qualification.py --reviewed $reviewedCheckout --corrected $correctedCheckout --corrected-sha $correctedSha --python311 $python311 --python312 $python312 --evidence $evidence
if ($LASTEXITCODE) { throw 'Qualification runner failed' }
& $python312 tests/support/analyze_issue37_requalification.py $evidence
if ($LASTEXITCODE) { throw 'Qualification analysis failed' }
```

The controller runs one trial process at a time, reverses the lead revision
between matched pairs and records the order, timestamps and exit receipts.
The seven standard scenarios each run three times per interpreter per revision.
The clock-alignment and PCM-isolation controls run once per interpreter per
revision and have separate totals. A completed trial must have a verified
receipt and digest before the controller can skip it on resume.

The heartbeat period is 5 ms and authenticated probes run every 20 ms. Each
trial has three warmups and 20 measured repetitions with 10 ms settle
intervals. The sleeping workload runs for 310 ms and idle observations run for
250 ms. Fake audio reads take 1 ms, fake Whisper takes 10 ms, and the measured
capture path adds a 250 ms fake Whisper stall. The raw heartbeat and probe
streams also cover the warmups, consistent with the independent review.
All event correlations use `perf_counter`. The standard trials retain the
production loop clock configuration.

After the paired trials, run the original benchmark on the corrected checkout
with each interpreter. Run each timing job to completion before starting the next.

```powershell
foreach ($python in $python311, $python312) {
    $version = & $python -c 'import sys; print(sys.version_info.minor)'
    $output = Join-Path $evidence "full-benchmark/corrected-3$version.json"
    & $python tests/support/measure_legacy_responsiveness.py --target-checkout $correctedCheckout --json-output $output --warmups 3 --repetitions 20 --heartbeat-ms 5 --stall-ms 250 --settle-ms 10 --fake-sync-delay-ms 0 --idle-window-ms 250 --audio-read-delay-ms 1 --whisper-delay-ms 10 --watchdog-seconds 25
    if ($LASTEXITCODE) { throw "Full candidate benchmark failed on Python 3.$version" }
}
```

## Follow-up cancellation and responsiveness qualification

The second pass uses `464f3f07c6a22dbce6090b50bed3032279ab93f2` for both
the corrected runtime and the measurement tools. The reviewed checkout remains
`b7faf381e10bf7c3d6ea480b784b1a16c2239c48`. The first pass above used
`31bf100a` for the runtime and `813903a9` for the measurement tools.

### What changed

- A pending worker call now receives cancellation when its caller requests it.
  The thread claims the call under the same future lock. If the thread already
  owns the call, the caller detaches and the owner waits for actual completion.
  Admission checks runtime stop again after queuing. Stop during cleanup
  discards a failed capture as well as a successful one.
- A held press cannot cue another LED after a failed capture attempt. An
  abandoned worker blocks the cue itself. Reply history advances only after
  speech succeeds, and the recording completion LED has a cancellation check.
- Optional motion failures are logged and retire the failed task. Listener
  and server failures still stop the runtime. Cancellation and shutdown
  interrupt motion sequences between driver calls. The hardware executor
  retains its completed and uncertain outcomes without replay.
- Idle listeners still poll at 100 ms while live. Runtime stop wakes the poll
  directly. A shorter shutdown changes how many callbacks the benchmark can
  observe, so compare rates as well as counts.
- Both sides use the same benchmark harness. It rejects early listener and
  motion exits, task failures and shutdown timeouts. Idle durations now use
  elapsed time. The nominal 250 ms idle and 310 ms sleep requests still use
  the stock event loop, which can wake early on this host.

### Verification on the follow-up source

CPython 3.11.0 and 3.12.2 each passed all 213 tests in the reviewed modules,
163 Issue #37 tests and 811 tests in the default CPU Gate 1 suite. Gate 1
includes both focused sets. Each command exited 0, including the lock check,
Ruff lint and format checks, mypy and the three legacy adapter syntax checks.
The archived logs and command arrays are under `regression/python311` and
`regression/python312` in the evidence directory named for the source SHA.

**Timing qualification remained unmet.** The follow-up passed the deterministic cancellation
and PCM checks. On Windows build 26340, the corrected standard runs had **163
of 59,774 callbacks at or above 20 ms** and **21 intervals above 50 ms**.
The p99 values describe the distribution. Neither gate uses a percentile.

### Standard trials

The 84 paired standard trials compare reviewed → corrected. The counts include
warmup callbacks. No diagnostic or calibration samples enter these totals.

| CPython | Heartbeats | Lag ≥20 ms | Per 1,000 | p99 lag (ms) | Max lag (ms) | Gaps >50 ms | Max interval (ms) | Probe p95 due-to-response (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | 34,960 → 29,910 | 102 → 85 | 2.92 → 2.84 | 15.06 → 15.09 | 41.39 → 886.73 | 4 → 21 | 60.13 → 887.47 | 16.46 → 16.77 |
| 3.12.2 | 34,714 → 29,864 | 110 → 78 | 3.17 → 2.61 | 15.19 → 15.21 | 54.15 → 30.60 | 5 → 0 | 71.16 → 48.29 | 16.21 → 16.12 |

All 16,913 attempted authenticated probes succeeded, including 17 responses
inside intervals over 50 ms. The schedule skipped 292 probe periods on 3.11
and 48 on 3.12. Successful responses do not erase a heartbeat miss.

### Robot capture trials

| CPython | Adapter | Median post-termination processing (ms) | Late 25 ms windows | Lag ≥20 ms per 1,000 | p95 turn (ms) | p95 probe due-to-response (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | Root buddy1 | 8.37 → 0.23 | 4/69 → 1/69 | 2.28 → 1.95 | 592.26 → 585.88 | 16.18 → 16.32 |
| 3.11.0 | Windows buddy1 | 8.35 → 0.22 | 4/69 → 2/69 | 2.98 → 2.11 | 589.87 → 576.99 | 16.23 → 16.27 |
| 3.11.0 | Windows buddy2 | 21.62 → 0.26 | 22/69 → 2/69 | 4.04 → 4.35 | 697.68 → 797.37 | 16.98 → 16.88 |
| 3.12.2 | Root buddy1 | 8.52 → 0.23 | 4/69 → 4/69 | 2.31 → 2.64 | 602.97 → 589.71 | 16.15 → 16.13 |
| 3.12.2 | Windows buddy1 | 8.51 → 0.23 | 4/69 → 2/69 | 2.58 → 1.97 | 593.35 → 588.76 | 16.01 → 15.97 |
| 3.12.2 | Windows buddy2 | 21.77 → 0.26 | 18/69 → 1/69 | 3.84 → 2.85 | 685.89 → 672.32 | 16.50 → 16.10 |

The preceding table includes all 69 windows per cell for comparison with the
first pass. The following breakdown uses only the 60 measured operations in
each cell, selected by the raw operation markers. A late window uses the same
overlapping-interval rule as above. Shutdown runs from the stop request until
the benchmark collects the listener and its companion tasks.

| CPython | Adapter | Median PCM after termination, ms | Late 25 ms windows | Median shutdown, ms |
| --- | --- | ---: | ---: | ---: |
| 3.11.0 | Root `buddy1` | 8.35 → 0.23 | 4/60 → 1/60 | 93.18 → 0.30 |
| 3.11.0 | Windows `buddy1` | 8.32 → 0.22 | 2/60 → 2/60 | 93.38 → 0.29 |
| 3.11.0 | Windows `buddy2` | 21.54 → 0.26 | 20/60 → 2/60 | 93.73 → 0.30 |
| 3.12.2 | Root `buddy1` | 8.52 → 0.23 | 3/60 → 3/60 | 93.07 → 0.32 |
| 3.12.2 | Windows `buddy1` | 8.49 → 0.23 | 2/60 → 2/60 | 93.61 → 0.30 |
| 3.12.2 | Windows `buddy2` | 21.74 → 0.26 | 15/60 → 1/60 | 93.32 → 0.31 |

Windows `buddy2` improved both PCM measures on both interpreters. On 3.11,
its first corrected capture trial accounted for 15 of the 21 long gaps and
had a p95 turn of 1,547.32 ms. The next two trials had p95 turns of 667.75
and 661.68 ms. The longest gap in trial 1 lasted 887.47 ms. The worker
recorded 186 events within it, including the end of capture and WAV removal.
About 435 ms elapsed from unlink completion to the next heartbeat. These
timestamps show worker progress during the gap and leave its cause unresolved.
All three trials remain in the results.

The earlier Windows `buddy1` capture regression on 3.11 did not recur across
all pairs. The normalized late rate and p95 probe time improved in two pairs,
and p95 turn time improved in all three. On 3.12, root `buddy1` capture lag
worsened in two pairs despite shorter p95 turns in all three. Root idle on
3.11 recorded 2.66 → 6.56 misses per 1,000 and 16.86 → 32.50 ms p95 probe
time. The first corrected trial had four long gaps and a 50.39 ms p95 probe
time, followed by 16.20 and 16.27 ms. Windows `buddy2` idle on 3.12 rose
from 1.77 to 2.76 misses per 1,000, with the increase confined to one pair.
These differences warrant caution when interpreting pooled timings.

### Sleeping controls and diagnostics

The first four timing columns report misses / callbacks. The two sleeping
controls count toward acceptance. The eight diagnostics are separate.

| CPython | Revision | Heartbeat alone | Authenticated sleeper | Clock alignment | PCM isolation | Standard early | Early-to-late / 1,000 early | Successful probes inside long gaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | b7faf381 | 1/1,412 | 12/3,488 | 3/584 | 5/2,744 | 30,134 | 3.35 | 6 |
| 3.11.0 | corrected | 1/1,412 | 6/3,480 | 3/564 | 9/2,354 | 25,500 | 3.22 | 17 |
| 3.12.2 | b7faf381 | 16/1,380 | 9/3,487 | 4/544 | 4/2,734 | 29,598 | 3.18 | 4 |
| 3.12.2 | corrected | 10/1,382 | 8/3,485 | 3/553 | 2/2,377 | 25,194 | 2.70 | 0 |

Clock alignment still produced late callbacks in each diagnostic. The
PCM-isolation control bypasses post-capture processing with checked output
while corrected capture still collects chunk statistics. Neither control
identifies a single cause for the misses. No control misses were subtracted.
The stock Proactor loop reported 15.625 ms resolution. The shortest observed
idle and sleeping operations were 219.47 and 281.60 ms across both revisions.

### Original full candidate benchmark

| CPython | Matched scenarios | Lag ≥20 ms | Gaps >50 ms | p99 lag (ms) | Max lag (ms) | Probe p95 due-to-response (ms) | Skipped probes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.11.0 | 21 | 51 | 2 | 15.05 | 31.42 | 16.30 | 19 |
| 3.12.2 | 21 | 37 | 2 | 14.78 | 41.94 | 15.95 | 22 |

Compared with the documented historical candidate, the matched profiles
recorded 55 → 51 and 42 → 37 lag misses on 3.11 and 3.12. Both went from
zero to two gaps over 50 ms. Historical timestamp arrays remain unavailable.
Neither rerun recorded a probe timeout or error. The unmatched Windows
`buddy2` idle workload recorded one and zero lag misses respectively and
no long gaps. Each separate calibration produced 20 deliberate long gaps.

| Scenario | Historical → follow-up p95 on 3.11, ms | Historical → follow-up p95 on 3.12, ms |
| --- | ---: | ---: |
| Desktop local turn through speech handoff | 258.48 → 265.67 | 254.74 → 253.74 |
| Desktop cloud turn through speech handoff | 258.64 → 265.09 | 262.03 → 268.87 |
| Root `buddy1` capture through transcript | 588.39 → 574.27 | 578.43 → 575.48 |
| Windows `buddy1` capture through transcript | 584.01 → 577.65 | 589.96 → 578.22 |
| Windows `buddy2` capture through transcript | 681.28 → 669.73 | 670.30 → 666.66 |

### Reproducing the follow-up

Use the [reproduction commands](#reproduction) above with a fresh evidence
root, a fresh corrected checkout and the follow-up commit
`464f3f07c6a22dbce6090b50bed3032279ab93f2` as both `$correctedSha` and the
runner checkout. Reuse the clean detached reviewed checkout if present.
Keep the standard, diagnostic and full runs sequential. The controller
reported zero failed attempts. The long gaps above are included in the raw
data. No external cause was confirmed.

The external evidence directory contains the exact commands, timestamps,
runner hashes, exit receipts and original review archive. To reproduce the
supplemental measured-only table from a copy of that evidence, run
`& $python312 "$evidence/reproduction/measured-turns.py" $evidence tests/support`
after analysis. Use the post-review analyzer from the PR for a relocated copy.
It accepts the legacy absolute receipt paths and verifies the trial identities
and digests against the copied files. The archived manifest wrapper still
expects paths at the original location. The supplemental script reads the 92
verified trials and writes `analysis/measured-turns.csv`. The original
analysis retains all callbacks.
The report covers CPU fakes and authenticated loopback only. No physical
device, live model or external service was qualified.

### BorgBrain contended-host stress test

Treat the December 19, 2026 follow-up timing run (approximately 06:04–06:25
Eastern) as a retrospective stress test on BorgBrain. The paired runner and
its receipts are valid. The host conditions limit what the run can establish
about the same build on a quiet machine.

The host owner reported afterward that an advanced reinforcement learning
training run and several other tests were running concurrently, and that free
disk space had fallen into the hundreds of megabytes. The exact free space,
process load and disk latency during each trial were unavailable. A later
read-only check found about 15 GiB free on C:. Windows logs show PowerShell
runtime failures and Hyper-V networking activity during the first corrected
Python 3.11 root idle trial. The event-log check found no matching event
during the worst Windows `buddy2` capture trial.

Across the corrected standard trials, **59,611 of 59,774 heartbeats
(99.73%)** were below 20 ms. All **16,913 attempted authenticated probes**
succeeded, with **340 scheduled probe periods skipped**. Two Python 3.11
trials accounted for **19 of the 21 intervals above 50 ms**. During the
longest interval (887.47 ms), the audio worker finished WAV cleanup about
435 ms before the next heartbeat. A fake read with a nominal 1 ms delay
took 203.34 ms in that trial, while its longest WAV write took 2.48 ms.
Those timings make host contention plausible and leave the specific cause
and its share of the misses unquantified. The corrected sleeping controls
also recorded 25 lag misses without PCM work.

The existing matched comparisons show that the PCM improvement held under
these conditions. Windows `buddy2` measured median post-capture PCM time fell
from 21.54 to 0.26 ms on Python 3.11 and from 21.74 to 0.26 ms on Python 3.12.
The late windows fell from 20/60 to 2/60 and from 15/60 to 1/60 respectively.
The deterministic correctness receipts still apply to the pinned source.
The timing record retains all 163 misses and 21 long intervals. Both strict
criteria remain unmet overall. The project owner subsequently authorized
merging the reviewed implementation so development can continue while
controlled requalification is deferred under Issue #37.

On BorgBrain, the preserved evidence is under
`C:/Users/darf3/Documents/DeskBuddy-evidence/issue-37/pr-42/464f3f07c6a22dbce6090b50bed3032279ab93f2/`.
Use `manifest.json`, `checksums.sha256` and the raw files there for the
contended-host comparison.

## Controlled BorgBrain requalification plan

This run is deferred. Issue #37 tracks the outstanding timing qualification.
The pinned comparison reproduces the stress-test build and isolates the effect
of the host conditions. If qualifying a newer development build, record its
source and runner revisions and report that comparison separately. The
post-review changes include audio cancellation monitoring and benchmark
lifecycle corrections, so the timing results above apply to `464f3f07`
and its original runner.

1. **Pin the comparison.** Record the PR and issue states. Use clean
   detached checkouts for the reviewed source
   `b7faf381e10bf7c3d6ea480b784b1a16c2239c48` and corrected source
   `464f3f07c6a22dbce6090b50bed3032279ab93f2`. Run the pinned corrected
   harness from the corrected checkout for both sides. Use the same locked
   CPython 3.11.0 and 3.12.2 environments, Windows build 26340 if still
   installed, stock event loop, authenticated localhost and CPU fakes.
   Record the actual build, source and runner identities and any differences.
2. **Reserve a quiet window.** Schedule the run after RL training,
   other tests and intensive background jobs have finished or have been
   paused by their owner. Record active processes and VM/WSL workload,
   power mode and actual free space on the OS, temp, environment and
   evidence volumes before and after the run. Restore C: headroom before
   timing. Around 100 GiB free is a practical planning target for a
   meaningful contrast with the contended run. Log the actual amount and
   confirm room for temp files and receipts. Leave routine OS protections
   enabled and record any maintenance that overlaps the run.
3. **Measure host activity on the same timeline.** Use one lightweight
   Windows performance-counter collector at roughly one-second intervals.
   Collect total and per-core CPU use, processor queue length, available
   memory, hard faults, disk latency and queue depth. Record the baseline
   process list and any known workload start and stop times. Capture a UTC
   and `perf_counter` pair at each end under the same system clock and
   retain the trial start and finish receipts for alignment. Verify the
   collector before the formal run. Its sampling can miss sub-second bursts.
   If severe stalls recur, investigate in a separate targeted scheduler
   trace so tracing overhead stays outside the acceptance measurements.
4. **Run the full matrix sequentially.** Apply the
   [reproduction commands](#reproduction) from the clean corrected checkout
   with the two SHAs above. Reuse the clean detached checkouts if present.
   Preserve all trial settings and run order, with three paired trials per
   interpreter for heartbeat alone, authenticated sleeper, root idle,
   Windows `buddy2` idle and capture on all three adapters. That is 84
   standard trials. Run the eight separate clock-alignment and PCM-isolation
   controls, then both full candidate profiles with the 21 matched workloads,
   calibration and unmatched scenario reported separately. Run any regression
   or smoke checks outside the measurement window. For unattended execution,
   use the single sequential runner, retain its checkpoint and exit
   receipts, and schedule an in-chat heartbeat to check progress. Resume
   only after verifying a diagnosed failure or interruption. Preserve all
   attempts and record any host-condition departure before interpreting the
   batch. If the quiet window was lost, retain the affected batch and use a
   fresh window for a complete controlled run.
5. **Preserve and assess.** Use a new evidence parent, for example
   `pr-42/controlled-<UTC-run-id>/<corrected-source-sha>/`, so the evidence
   leaf is still the corrected SHA and the stress-test archive is preserved.
   Verify the original review ZIP against the existing SHA-256 in the
   reproduction steps. Save raw heartbeat, probe and stage timestamps,
   per-trial and aggregate summaries, host telemetry, checkpoint, exact
   commands, exit receipts, archive inventory and checksums. Verify the 92
   trial receipts and both full profiles before publishing the assessment.
   Compare against the matched reviewed runs and the preserved stress test,
   including the 25 ms PCM windows and any reproducible regression. Keep
   historical arrays unavailable where only historical summaries exist.

**Decision rule.** Every measured heartbeat must have scheduling lag
**below 20 ms**, and there must be **zero consecutive observed intervals above
50 ms**. Include every callback covered by the existing standard runner,
including warmups. Report p99 separately. Diagnostics and calibration retain
their separate totals, and control misses stay in the standard workloads
where they occurred. Report the full candidate profiles against the same
thresholds with the historical matched and unmatched distinctions. Any
remaining timing failure keeps the corresponding criterion unmet. Record
results and limitations in Issue #37, with the provenance of the source
actually measured.

## Opt-in qualification on a provisioned runtime

Live inference, GPU headroom, and physical capture and playback remain
unqualified by the CPU-only runs in this report.

1. Use the [legacy setup guide](setup.md#legacy-capabilities-and-boundaries) to
   select a supported profile and provision local weights, runtime libraries,
   and only the devices exercised. Use a dedicated data directory and cache
   settings, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, and verify
   configured model and device paths before launching. Use the intended
   Linux/CUDA/NCCL profile for the Large tier. A CPU or Windows fake run
   does not establish support for that profile.
2. Invoke the selected adapter and the desktop explicitly. For example,
   from the checkout in separate terminals on a supported configuration,
   run `uv run --no-sync python -X dev buddy1.py` and
   `uv run --no-sync python -X dev start_bot.py`. Choose **Local Only** and
   the provisioned tier in the chooser. To qualify a Windows adapter, launch
   `windows/buddy1.py` or `windows/buddy2.py` in place of `buddy1.py` on
   its provisioned host. Use the expected robot bind address and an isolated
   loopback client with the same configured secret.
3. Log cold startup separately. During a controlled warm turn, capture a
   monotonic heartbeat on the exercised loop and time from authenticated
   transcript receipt to speech handoff. While the operation is active,
   issue authenticated connectivity checks from an independent client.
   The [optional loopback smoke command](testing.md#optional-integration-tests)
   checks reachability without consuming a transcript. For device
   qualification, also exercise capture with a known utterance, verify WAV and
   microphone cleanup after cancellation, verify vision with an intended camera
   or local image, and check a later turn after an abandoned operation returns.
4. Record the source revision, OS, Python, dependencies, model and device IDs,
   sample counts, operation durations, lag/blocked intervals, loopback probes,
   shutdown behavior, and any errors. For a GPU configuration record actual
   peak VRAM separately. Record each omitted path as unqualified. See
   [Gate 2 and Gate 3](../.agent/rules/deskbuddy-verification-gates.md) for
   real-runtime targets.
