# Packaging and configuration baseline

## Python and dependency decisions

The installable baseline supports CPython 3.11 and 3.12. Python 3.11 supplies
stdlib `tomllib`; 3.12 is the checkout default. We do not infer 3.14 compatibility
from REPORT_2026_UPDATE.md. Old Torch 1.13 and SciPy 1.7 wheels do not cover the
chosen range, and the old Torch/torchvision freeze is internally inconsistent.

The optional local compatibility set uses Torch 2.4.1 (Python 3.11/3.12 wheels),
Transformers 4.36.2 (GPT-J/GIT APIs and Python 3.12 tokenizer wheels) and Accelerate
0.25.x. NumPy stays below 2 for the retained Torch generation. No new model or
conversation logic is introduced. These pins establish a resolvable optional
dependency set; GPU inference, custom Accelerate fork equivalence and the old
unversioned local DeepSpeed checkout are not certified by core tests.

The `cloud` extra provides the modern instance-based OpenAI SDK for both
local HTTP inference and OpenAI's explicit cloud endpoint. It does not install
local weights, Torch, DeepSpeed, or hardware SDKs. Legacy cloud requests use a
separate sync adapter on the existing worker. The legacy GUI can still load
classifiers, embeddings, and other legacy model assets; its retired model IDs
may fail explicitly without fallback.

For a lightweight modern session, install `uv sync --locked --extra cloud` and
set `DESKBUDDY_MODEL_PROVIDER=local`, `DESKBUDDY_LOCAL_MODEL_ID` to the
server's model name, `DESKBUDDY_LOCAL_MODEL_ENDPOINT` to its OpenAI-compatible
base URL (Ollama, LM Studio or llama.cpp server), and optionally set a dedicated
`DESKBUDDY_LOCAL_MODEL_API_KEY`. A local provider never receives
`OPENAI_API_KEY`. For cloud, explicitly set `DESKBUDDY_MODEL_PROVIDER=openai`,
`DESKBUDDY_OPENAI_MODEL` to an available chat model, and `OPENAI_API_KEY`.
Cloud requests may incur API charges. The modern provider and explicit
`--prompt` diagnostic send a completion-token cap
(`DESKBUDDY_OPENAI_MAX_OUTPUT_TOKENS`, default 256); a modern turn may use a
smaller cap but cannot exceed it. This is not an input-token limit, monthly
spending limit, or a usage ledger, and the retained legacy GUI/helper cloud
requests do not use this control. Do not enable unattended paid modes without
separate accounting and approval. There is no automatic provider fallback.
Unset a nonempty `OPENAI_CUSTOM_HEADERS` before running any modern or retained
cloud request; the SDK can otherwise override explicit authorization or forward
unrecognized headers. DeskBuddy rejects that configuration without sending a
request or changing the process environment.

Run `deskbuddy --chat "Hello"` for one conversational turn or
`deskbuddy --conversation` for independent, bounded in-process conversation
history; enter `/quit` to exit. Add `--stream` to consume provider deltas and
buffer them until a successful final reply. Interrupted streams do not commit
history or publish partial speech. The selected persona and turn timeout can
be set in `DESKBUDDY_CONVERSATION_SYSTEM_PROMPT` and
`DESKBUDDY_CONVERSATION_TIMEOUT_SECONDS`.

From a full source checkout, `python start_bot.py --robot-conversation`
explicitly uses the existing authenticated transcript poll/ACK and reply
speech commands. Set the same environment/configuration used for the existing
robot transport, including `DESKBUDDY_ROBOT_AUTH_SECRET`. This preserves
transport semantics and sends exactly one reply per completed turn, with no
automatic resend after unknown delivery. This path requires a reachable,
configured robot server; offline tests use fakes, not real hardware.

The existing `deskbuddy --prompt` diagnostic is unchanged in scope: an
explicit one-shot OpenAI request, no history, classifiers or robot actions.
Configuration/input errors return exit code 2. Typed provider failures return
exit code 1; credentials, provider body and malformed-response contents are
redacted. Ordinary `deskbuddy --headless` remains entirely offline.

Official compatibility references: [PyTorch releases](https://github.com/pytorch/pytorch/blob/main/RELEASE.md),
[compatible Torch releases](https://pytorch.org/get-started/previous-versions/),
[Whisper metadata](https://github.com/openai/whisper/blob/main/pyproject.toml),
[Picoh distribution](https://pypi.org/project/picoh/),
[OpenAI SDK migration](https://github.com/openai/openai-python/discussions/1495).

## Lock workflow and wheel installation

`uv sync --locked --no-editable` installs core and refuses a stale lock.
Source-file cache keys ensure subsequent non-editable syncs rebuild the package
when its Python sources change.
The supported uv minimum is 0.9.26. `uv sync` is also a one-command developer
bootstrap but installs the project editable; an editable install is not required.
Developer tools are explicitly enabled by `--group dev`, including pytest-asyncio
for the transport suite's coroutine tests. pytest-asyncio 1.4 requires pytest 8.4
or newer; the dev group retains pytest below 9 and the lock selects compatible
versions. Async tests use automatic discovery and function-scoped fixture loops.
uv resolves optional extras into one universal lock without installing them during
core synchronization.

To intentionally change dependencies, edit pyproject.toml, run `uv lock`, review
the lock diff and run `uv lock --check`. Regenerate the compatibility export with:

```console
uv export --locked --no-dev --no-emit-project --format requirements-txt --output-file requirements.txt
```

That export contains core third-party dependencies only. It does not install the
DeskBuddy package; use the documented uv sync or install a wheel. Build with
`uv build`, then install `dist/deskbuddy-0.1.0-py3-none-any.whl` in an independent
environment to test the ordinary package boundary. No root legacy script is
bundled into the wheel.

## Configuration API and path resolution

```python
from deskbuddy import load_settings

settings = load_settings(overrides={"robot_host": "127.0.0.1"})
# Immutable settings; no shared mutable singleton.
```

Sources, highest priority first: function `overrides`, process environment,
explicit dotenv, TOML, defaults. Function file arguments override environment
file selectors. Environment variable names are `DESKBUDDY_<UPPERCASE_FIELD>`;
`openai_api_key` alone maps to `OPENAI_API_KEY`. Secrets use SecretStr and are
excluded from bootstrap output. A missing explicit config/env file is an error;
an absent default TOML file is allowed. TOML requires a single `[deskbuddy]` table
and unknown fields are rejected. Dotenv expansion is disabled to avoid surprising
interpolation of secrets. Examples are `.env.example` and `deskbuddy.example.toml`.

| OS | Default data | Default cache | Default config file |
| --- | --- | --- | --- |
| Windows | `%LOCALAPPDATA%/DeskBuddy` | `%LOCALAPPDATA%/DeskBuddy/Cache` | `%LOCALAPPDATA%/DeskBuddy/deskbuddy.toml` |
| Linux | `$XDG_DATA_HOME/DeskBuddy` or `~/.local/share/DeskBuddy` | `$XDG_CACHE_HOME/DeskBuddy` or `~/.cache/DeskBuddy` | `$XDG_CONFIG_HOME/DeskBuddy/deskbuddy.toml` or `~/.config/DeskBuddy/deskbuddy.toml` |
| macOS | `~/Library/Application Support/DeskBuddy` | `~/Library/Caches/DeskBuddy` | `~/Library/Application Support/DeskBuddy/deskbuddy.toml` |

Relative data_dir is appended to the default OS data directory. Other relative
path fields and image-file camera sources resolve under data_dir, independent of
the working directory or config file location. Default offload_dir is
cache_dir/offload. A stream URL or nonnegative camera index requires no device
access during validation. Explicit checkpoint/tokenizer directories and image
files must exist. Directory creation occurs only at explicit legacy runtime
startup/writes through `prepare_directories()`.
Camera stream URLs require a scheme, hostname and valid port, when supplied;
malformed URLs are rejected by bootstrap without contacting the camera.

Move existing `question_file.json`, `history_verbatim.txt` and `history_summary.txt`
from the old checkout to the configured data_dir yourself before starting the
legacy application. No automatic migration or overwrite is performed.
Retained legacy stateful routes (`talk_history`, `talk_medium_with_history`, and
`talk_medium_API_with_history`) store clean `(user, assistant)` pairs without
prompt/persona wrappers, keeping local and cloud history isolated. History is
bounded by `DESKBUDDY_MAX_HISTORY_MESSAGES` (default `20`, non-system) and
`DESKBUDDY_MAX_HISTORY_CHARS` (default `8000`, non-system), dropping the oldest
complete turn pairs while preserving the cloud `system` prompt (and keeping the
newest pair intact if it alone exceeds the character budget). The cloud route
also bounds its historical messages before the first provider call; the system
prompt and new user request are not part of that historical-message budget.
Unmatched cloud history messages are omitted rather than treated as completed
turns.
`DESKBUDDY_HISTORY_CHECKPOINT_TURNS` (default `10`) controls the awaited export
cadence across all three stateful routes: local-only checkpoints append an
available non-blank summary to `history_summary.txt` before atomically replacing
`history_verbatim.txt`. Local clarification and QA turns bypass routine context
preparation but summarize the prospective committed history when a checkpoint
is due. If summarization fails or returns blank, the verbatim export proceeds
without a summary append. Cloud checkpoints write `history_verbatim.txt` only
(no extra OpenAI summarization call). Empty, malformed, speaker-marker-only,
or failed non-cancel generation returns `""` without committing history or
dispatching speech; literal speaker labels within response prose are preserved.
`asyncio.CancelledError` rolls back in-memory turn state. A checkpoint counter
already consumed at export authorization remains `0`; an authorized file write
may finish after cancellation, including a summary ahead of verbatim, as in
[the #37 cancellation contract](issue-37-responsiveness.md#ownership-and-cancellation).
A normal error publishing the second file restores the previous summary bytes
(or absence) under the export lock; a secondary filesystem error preventing
rollback is logged and any staged `.rollback` copy is retained for recovery.
The two-file operation is not a crash-atomic transaction. Non-cancel export
errors log a warning while keeping the valid in-memory turn and returning the
reply.
Large mode
requires `DESKBUDDY_CHECKPOINT_DIR` and `DESKBUDDY_TOKENIZER_DIR`; neither defaults
to a checkout directory. Medium mode's saved Accelerate state also requires an
explicit checkpoint_dir. Auxiliary pretrained model identifiers now have settings
fields too, retaining their existing defaults. Persona, sampling and classifier
behavior remain unchanged. Install a spaCy model matching the selected spaCy
version separately (for the default spaCy 3.7.x, use `en_core_web_trf` 3.7.x), or
configure `spacy_model_id` to a compatible locally installed model. The historical
3.4.1 model wheel is not suitable for the new 3.7.x library.
An empty or one-entry question bank skips semantic search and returns the existing
language-model fallback signal; it never tries to embed an empty collection or
compare two missing candidates.

The question bank is a UTF-8 JSON object with string questions and nonblank
string answers. A missing bank is treated as empty. DeskBuddy reports
`malformed-file` for invalid UTF-8, a byte order mark, or invalid JSON,
including nonstandard numeric constants. A JSON value with the wrong
structure reports `invalid-shape`. A malformed or wrong-shaped bank stays
on disk and saves refuse to overwrite it.

If a bank cannot be decoded, validated, or read, conversation lookup skips
saved answers and warns with the path and reason. The same failure warns once
until the bank can be read or saved successfully or the failure reason
changes. The process remembers up to 32 paths. Filesystem failures are reported
by exception type. The desktop writes warnings to stderr.
When started without stderr (such as with `pythonw.exe`), it writes them to
`botcortex.log` in the configured cache directory. It checks that the file can
be opened at startup. If opening fails, the model chooser shows a diagnostics
warning when its event loop starts.

To recover, stop DeskBuddy and make a copy of the damaged file. Restore a
valid backup to `question_file.json` or move the damaged file aside to start
with an empty bank. Keep the copy for inspection or eventual migration.
Conversation lookups do not automatically save changes to the bank.

Within one DeskBuddy process, reads and saves are serialized. A question-bank
save creates its data directory as needed. Model cache and offload directories
are created separately by runtime setup. Each save syncs the temporary file
before publishing a complete replacement on the local filesystem. A failure
before replacement leaves the prior file intact. The last successful full
replacement wins. This contract covers normal local filesystem operation.
Power-loss durability of directory metadata depends on the filesystem.
Run separate writing processes with separate data directories.

The legacy format still accepts blank question strings. Escaped adjacent UTF-16
surrogates follow JSON decoder behavior and may be read back as one Unicode
character. Existing-bank validation reads the file before each replacement.

`device=auto` keeps CUDA-if-available/CPU fallback when the legacy runtime asks
for a device; `cpu`, `cuda`, `mps` are explicit preferences. Unsupported hardware
is rejected when the optional runtime resolves it, without importing Torch for
bootstrap. GPU/CPU budgets accept `auto` or positive integer MiB/GiB values.
Automatic CUDA placement limits reserve 20% of the detected device-0 total VRAM
from its currently free memory. A fully free 8 GiB card therefore permits at most
6.4 GiB of placement, with a lower limit when other allocations are present;
larger and smaller cards use the same headroom rule. Explicit GPU limits that
exceed the remaining safe budget fail when the optional runtime resolves hardware.
CPU-only mapping reads available RAM without probing CUDA. These limits replace
the workstation's fixed 7GiB/48GiB maps; unspecified CPU limits remain automatic.
They are placement guards, not a claim of measured peak inference headroom or a
DeepSpeed runtime rewrite.

## Legacy capabilities and boundaries

The root `start_bot.py --headless` dispatches to the packaged CLI before legacy
imports. The ordinary GUI remains a source-only compatibility entry point and
requires a working Tk environment and combined optional extras. A Linux legacy
model environment can resolve with `--extra local --extra legacy --extra cloud
--extra vision --extra speech`; it still needs model assets, spaCy's matching
`en_core_web_trf` model, distributed-launch configuration, native compilers/CUDA
where used, FFmpeg and PortAudio. Installing those components and qualifying
actual inference is separate from the small CPU-only baseline. Do not run
`--all-extras` as a general bootstrap instruction.

DeepSpeed is Linux-only and experimental because the old local checkout's version
is unknown. Its source build needs special handling documented in pyproject.toml;
`tool.uv.extra-build-variables` sets `DS_BUILD_OPS=0` to defer native op compilation
to the optional runtime instead of requiring Torch/CUDA merely to resolve the lock;
this does not pull Torch into core.

### Legacy CUDA/NCCL profiles

The retained `BotCortex.load_all_models()` dispatcher calls
`deepspeed.init_distributed("nccl")` for **Large mode with either provider** and
**Medium mode with OpenAI**. Those profiles require Linux, an NVIDIA CUDA device,
a PyTorch build with NCCL support and a configured distributed launcher. They
cannot honor `device=cpu`, `device=mps`, or `device=auto` when it resolves to CPU.
The settings schema accepts those device preferences for other capabilities; a
successful headless validation does not qualify these legacy profiles. Local
Medium selects BlenderBot without this NCCL initialization, but the legacy GUI
still imports the combined legacy dependencies and remains unqualified here.

Model-runtime migration (#8) must replace this NCCL dependency or add a
profile-specific capability guard before initialization/model loading. This is a
documented legacy limitation, not a change to model routing in the packaging
baseline. The packaged headless command and one-shot cloud diagnostic never enter
these profiles and need no CUDA/NCCL installation.

Optional local/vision/speech libraries do not initialize merely because `deskbuddy`
is imported. BotCortex's VQA weights now load
only when a configured vision question is requested. Capture, model loading and
inference run in a worker thread; a thread lock serializes the shared VQA model,
including first-load initialization. Failed loads publish no partial cache and
may be retried. Camera captures are released without OpenCV GUI cleanup, so the
headless OpenCV extra remains usable. The research-only
`dialogue_management.py`/`train_h_memory.py` are not package startup paths.
Those historical research scripts intentionally retain working-directory-based
`training_data.json` input and `trained_model.pth` output. Run them from a dedicated
training directory; they are not part of the portable production bootstrap.

The published Picoh package has an unconditional comtypes dependency and no
useful Requires-Python metadata; the `picoh` extra is therefore Windows-only until
vendor support on other OSes is qualified. Bootstrap remains portable without it.
The bundled `windows/picoh.py` is a historical custom vendor copy with import-time
device/data behavior and missing adjacent resources, not the installed package.
The vendor's `picohData` paths remain vendor-controlled; no vendor rewrite or TTS
change is attempted. `windows/buddyreqs.txt` is retired; use the optional extras.

`activateBuddy.ps1 -Headless` resolves this checkout from PSScriptRoot and runs the
bootstrap; its default legacy hardware mode uses the installed speech/Picoh extras.
It no longer activates a machine-specific virtualenv or changes to a personal path.

## Issue #4 transport configuration

The robot client, server, and Windows copies use canonical DeskBuddy settings
for the authenticated JSON transport introduced in PR #28. The transport
requires a nonempty shared secret before client or server startup.

| Settings field | Transport use |
| --- | --- |
| `robot_host` | Client target address |
| `robot_bind_address` | Server bind interface, independent of the client target |
| `robot_port` | Client/server TCP port |
| `robot_auth_secret` | Authentication secret; require a nonempty value before transport startup |
| `robot_connect_timeout_seconds` | Connection establishment deadline |
| `robot_timeout_seconds` | Request/I/O deadline policy |

`DESKBUDDY_ROBOT_AUTH_SECRET`, `DESKBUDDY_ROBOT_CONNECT_TIMEOUT_SECONDS`, and
`DESKBUDDY_ROBOT_TIMEOUT_SECONDS` are the corresponding environment names.
The transport derives phase deadlines from validated settings and applies
command-specific timeouts for long speech and wait commands. The current
5-second default is the base timeout.

See the [testing guide](testing.md) for the locked CPU-only checks and loopback
transport tests. Keep the repository root a non-package (no root `__init__.py`);
production packages belong under `src/` or in the temporary `transport/` boundary.

### Transcript delivery

Run one desktop conversation client per robot and one robot server per adapter
process. Server instances in the same legacy adapter process share capture
state, so starting another instance can clear the first instance's queue.
Updated robot adapters queue up to 32 finalized nonblank transcripts in memory,
in capture order. Each utterance gets its own ID, so separate utterances with
identical text can both reach the desktop. A full queue rejects new arrivals.
Transcripts too large for a signed poll response are rejected. Those warnings
omit transcript text.

The desktop begins a turn after an authenticated acknowledgement confirms that
the robot removed the queued transcript. Polling and acknowledging use two
authenticated requests on the same connection. A lost poll response leaves it
pending.
A lost acknowledgement can lose that turn if removal already happened. A
desktop crash after acknowledgement can also lose that turn. A reconnect can
deliver pending entries, while a robot restart clears the in-memory queue.
Uncertain speech delivery still uses `ExecutionOutcomeUnknown` and does not
resend the speech action. Before an unpinned side-effecting request, the client
opens a fresh socket once the previous exchange is older than the configured
read timeout minus a safety margin, measured from when the client sent that
request. The margin is 20% of the timeout, capped at one second. Observed
socket closures also trigger pre-send
reconnection. Desktop polling and speech each use the configured connect
timeout as a separate socket setup budget. An acknowledgement stays on the
poll connection and retains the standard response grace. Empty polls wait 100
ms. Polling failures back off from 100 ms to 5 seconds and reset the delay
after a successful poll.

An older desktop can still use an updated robot via `check_for_response`. An
updated desktop warns and falls back to legacy text polling for a connection
when the authenticated robot explicitly reports that `poll_transcript` is
unsupported. Legacy text deduplication carries across a socket replacement
preceding speech so the client can suppress the same stale value on the next
poll. It resets when polling reconnects, which can expose stale text because
legacy servers send no utterance identity. The first transcript poll selects
the robot server's mode.
Legacy polling discards any pending ID entries and keeps only the adapter's
latest-text behavior. Text that exceeds the signed legacy response limit is
skipped. Restart the robot server to switch between legacy and ID-based polling.
The server rejects a request for the other mode until then.

Listening during playback can capture the robot's own speech as a new
utterance. [#35](https://github.com/dhar174/DeskBuddy/issues/35) tracks capture
and transcription. [#36](https://github.com/dhar174/DeskBuddy/issues/36)
tracks playback and capture coordination.
[#37](https://github.com/dhar174/DeskBuddy/issues/37) tracks measuring and
bounding event-loop blocking, including synchronous capture and inference.

## Larynx Docker limitation

`larynx.Dockerfile` is retained byte-for-byte. It builds a Debian `.deb` under
Bullseye using dpkg/buildx and copies it into Ubuntu; it is not a DeskBuddy core
Python image. `download/`, `local/`, `licenses/`, `larynx/`, `debian/` and LICENSE
from the upstream/custom Larynx build context are absent here. Its requirements.txt
must be Larynx's own requirements, not DeskBuddy's new core export. Building it
from this repository root is not supported. Do not replace its base with a plain
Python image or claim it has been modernized/tested. TTS restoration belongs to #11.


### Optional guarded OpenAI spending (modern conversation only)

A per-request completion cap is not a monthly budget. To use the guarded modern
OpenAI route, obtain owner-verified **standard service tier** list prices for the
exact pinned model, in integer microdollars per million tokens
(USD $1 = 1,000,000 microdollars), and a verified maximum input context/token bound
for that model. Use the model's full permitted input-token bound; do not substitute
a typical prompt length or token estimate. The guard reserves the full input bound
plus the configured maximum completion tokens (including reasoning tokens) for
each one-choice request before the SDK can send it. It prices all input at the
uncached rate, rounds up, and rejects a request if the reservation cannot fit.
No prices or model availability are supplied by the software.

Set `DESKBUDDY_OPENAI_BUDGET_ENABLED=true` and
`DESKBUDDY_OPENAI_BUDGET_POLICY_FILE` to the path of an owner-verified JSON policy.
Relative policy filenames resolve against the configured data directory, not the
process working directory. The file must contain these fields (all placeholder strings below must be replaced;
this is deliberately **not a working price configuration**):

```json
{
  "model": "exact-versioned-chat-model-id",
  "pricing_revision": "owner-verified-tariff-revision",
  "expires_utc": "owner-verified-expiration-in-UTC",
  "input_micros_per_million": "positive integer",
  "output_micros_per_million": "positive integer",
  "input_token_upper_bound": "positive integer",
  "monthly_limit_micros": 20000000
}
```

The last value can be lower but cannot exceed $20. The model must match the
configured model and the actual response model, not an ambiguous alias.
Initialize one durable SQLite ledger at
`settings.data_dir / "openai-budget.sqlite3"` explicitly with
`deskbuddy.providers.cloud_budget.CloudBudget.initialize(path,
existing_month_spend_micros=verified_current_month_spend)`, after reconciling
already incurred project charges. This is an operator action, not automatic
startup setup: a missing, corrupt, locked or frozen ledger refuses paid requests.
Keep the same data directory across all guarded processes; never delete, replace,
copy-as-new, or silently reinitialize an existing ledger. Do not use the same
project/key for unaccounted applications, and do not unset the guard or select a
different data directory in another paid session. The software cannot enforce
spending by external processes or a separately configured unguarded client.

Successful requests settle from validated provider token counts. Streaming
requests explicitly ask for the final usage-only chunk; missing/malformed usage,
an interrupted stream, cancellation, timeout, or uncertain cost retains the
reservation, even when the user receives no reply. Unresolved reservations carry
forward across UTC calendar months; cross-month settlements count conservatively
in the reservation, dispatch and settlement months. After the lazy SDK client
is available, the ledger atomically authorizes each dispatch exactly once,
revalidating policy presence, contents, expiry and ledger state at that point.
A freeze or missing/changed policy before authorization prevents the send.
Transactions already durably authorized (including in-flight SDK requests)
cannot be globally recalled; retain their reservations until valid settlement.
In-development pre-authorization ledger schema versions are rejected rather
than silently migrated or reset. Usage beyond the verified bound freezes subsequent
requests; no automatic reset or release of ambiguous reservations is provided.
Operator reconciliation against project billing is required for ambiguous or
frozen records. The ledger stores attempt identifiers, pricing and model
identifiers, month, reserved/settled microdollars and token counts, not input or
reply content, audio or API secrets.

While the guard is configured, the retained synchronous diagnostic
(`--prompt`) and legacy classifier/GUI cloud calls fail closed; use only the
modern `--chat` or `--conversation` routes. Local-compatible generation is
unaffected. Paid live qualification is separate: verify exact project balance,
current model and tariff first, then use only synthetic text, with a tiny explicit
token cap and no robot/microphone transcript. The guarded path has offline tests;
no live provider charge or availability is implied.

## Opt-in aligned speech rehearsal

The modern conversation composition accepts an explicit embodiment dependency.
The aligned speech slice separates text synthesis, native sample-clock alignment,
and a rehearsal-only viseme sink. It does not auto-select any device, invoke
serial/motor commands, capture audio, or replace existing robot speech delivery.
A composition selecting the legacy reply speech adapter cannot also select an
embodiment.

An application owner can provide a trusted, fixed local worker invocation,
an existing absolute bundle directory, and a private pinned voice identity and
phoneme inventory. Request input is only a bounded text string and request ID.
The specific worker must emit its typed response, canonical PCM16 mono audio,
and completion/hash receipt under that request ID. No user-provided model or
file paths, downloaded weights, serialized Python objects, network fallback,
or environment-based worker discovery are supported.

The local adapter validates the request and hash-bound audio and native token
coverage before handing any result to the caller. Sentence text is bounded
worker metadata, not independent proof of linguistic coverage or semantic
equivalence to the supplied text. The trusted local phonemizer/model is
responsible for normalization and pronunciation; the request digest binds
identity, not a transcript verification claim. Duplicate request IDs are
rejected; only one request may be active per provider instance and bundle root within the process. The one-shot adapter remains available. The opt-in warm session below supports a bounded persistent worker.
A cancellation, timeout, malformed result or uncertain worker outcome
quarantines that instance and its bundle root in the process. In a Windows-to-WSL composition, do not instantiate
a replacement process until the independently bounded Linux worker has stopped. Cross-process ownership remains an explicit single-owner launch requirement.

Explicitly supplied historical two-value mouth lookup data stays outside the
repository. Nonlexical spans keep their native sample extent, not assumed
silence. Exact lookup matches and an explicitly supplied historical fallback
are distinguished. Without a fallback, an unmapped lexical phoneme fails
before rehearsal begins. No values are claimed as calibrated actuator targets.
The rehearsal sink receives typed planned frames only while its playback clock
shows the corresponding interval active; expired intervals are skipped, not
replayed. Cancellation attempts playback stop and sink rest once each under
cooperative deadlines. Any error, timeout, cancellation or unconfirmed cleanup
quarantines that rehearsal instance before any further output. An operational failure or cancellation also retires the rehearsal even if stop/rest succeed; cleanup cannot undo a partially delivered action. This conservative contract retires even a failure before playback. All operational dependency awaits (synthesis, playback start, clock wait and sink delivery) are owned child tasks with finite cooperative deadlines and absolute monotonic checks. The bundle provider rejects late or cancellation-suppressing worker outcomes and quarantines its root. Noncooperative physical/WSL adapters still need independent termination. Rest is still
attempted after a stop failure, and original cancellation is preserved. A
noncooperative dependency cannot be treated as confirmed stopped; this remains
a fake-only rehearsal seam pending device-level supervision.
Actual device playback clock validation, physical motor calibration, sustained
warm synthesis, and opt-in real conversation remain independent gates.

Deterministic qualification: run the aligned speech tests, the conversation
composition tests, and the typed orchestrator tests. No hardware or paid call
is needed. Local evidence for a private retained voice/model and historical
mapping is not packaged, uploaded, or assumed available in another checkout.



## Playback-only monitor wake envelope

The explicit MonitorWakeEnvelope adds the owner-qualified monitor cue without
changing the source AlignedSpeech, PCM, native phoneme spans, rate, or weights.
Its PCM16 mono buffer uses a low-amplitude 440 Hz tone (0.5 s, raised-cosine
50 ms ramps), 0.3 s silence, original speech body byte-for-byte, and 1 s silent
tail. All extents are integer samples at 22,050 Hz. Playback sample 17,640 maps
to native sample zero; the exclusive speech end starts the tail. The
EnvelopeVisemePlan only permits an active lexical pose inside the exact speech
body. Nonlexical and zero-width spans, pre-roll, and tail cannot produce a pose.
A future calibrated controller must ensure rest before pre-roll and at speech
end and supervise its actual rendered sample clock; this pure plan does not
claim actual motor actuation, audio-device timing, or transport capability.

LarynxSynthesisProfile separately expresses a canonical digest of the worker
profile (integer milliscales). The historical default is noise 667, length
1000, denoiser 2. A separately pinned worker can explicitly adopt a selected
profile such as length 1350 and return its digest as part of expected
provenance. Neither the profile object nor the playback envelope silently
changes the native worker, model or alignment.


## Optional warm local speech session

The reusable `WarmInvocation` in `deskbuddy.warm_speech_worker` adopts the
bounded line-oriented local worker protocol. It accepts an application-owned
absolute fixed executable/argv, a private worker file and SHA-256, an explicit
synthesis profile SHA-256, and a maximum of eight turns. No worker is selected
or started by normal CLI startup. An adapter must configure a finite independent
worker lifetime (including child termination for WSL launchers); this is an
external worker responsibility, not guaranteed by stopping a Windows launcher.

`WarmSpeechSession` pairs this lifecycle with `LocalBundleSpeechProvider`,
validating each completed bundle before use. Prewarm is explicit; one active
request or prewarm; session-level close reserves ownership before delegation and refuses closure during admitted synthesis; strict ready, response, and close frames; bounded stderr discarded,
not logged; no automatic restart or replay; and close in the composition's
finally block. If bundle validation fails after a successful worker response,
the session is closed. Uncertain cleanup quarantines the invocation and
requires independent proof that the worker stopped. A trusted worker may
implement the native profile and voice privately; neither model weights,
voice metadata, GPU data, nor microphone data are bundled here.

The corresponding private Windows/WSL prototype has produced valid repeated
native-alignment speech with a single warm process. A local robot prototype
has also rendered exact generated speech using sample-clock-driven lip motion,
with owner-observed audible playback on retained-response trials. This is not
qualification of this portable API or default hardware activation, does not
prove mechanical latency, and a fresh local capture-to-audible-turn has also been observed in the private prototype. Intermittent acoustic silence on earlier technically drained streams remains under investigation; portable integration and repeated physical qualification are separate. The private device values and audio evidence are
deliberately not distributed. Portable tests use only synthetic workers.

The portable `deskbuddy.render_clock` module exposes an explicit lower-lip
calibration supplied by the owner, integer resampling-boundary mapping from
native spans, current-window-only `RenderLipPlan`, acknowledged/rate-limited
`LipScheduler`, and independent native-versus-motion clock guards. It does
not choose or operate a device. Physical adapters must honor the native
guard before motion or audio writes, permanently quarantine tighter motion
faults without replay, and perform bounded neutral/detach cleanup through one
exclusive device owner. The guard does not measure an audio clock on its own.
The `PeakSummary` stores only counts and maximum numeric peaks by phase of
the current utterance. An endpoint meter is aggregate before volume
attenuation, not proof of a particular source or acoustic audibility; an
own-session meter is stronger process-local evidence but still not proof
that a person heard the output. No cross-app recording is involved.

Private runtime qualification used actual event-driven Windows render clocks
and independently observed lower-lip motion alongside correctly heard
speech, while earlier technically complete playback was inaudible. This
portable type/clock contract is not a claim that a generic hardware driver
or any particular calibration is qualified. Keep private device endpoints,
serial identity, mappings, recordings, and calibration outside tracked source.

## Explicit local voice turn composition

`LocalVoiceSession` in `deskbuddy.local_voice_session` composes an explicit
operator-owned capture adapter, local conversation provider, owned aligned
speech provider, and aligned playback adapter. It does not start a microphone
or audio device by import or normal CLI use. Only an explicit loopback local
HTTP model configuration is accepted by this voice composition. An owner
capture adapter must provide Start/Finish/Cancel readiness, independently
bounded microphone stream closure, and a locally recognized in-memory
transcript (3-12 s samples, bounded text). Neither this composition nor the
portable tests write raw audio or transcript to disk. Speech delivery is
bounded to a concise turn, validates request identity and native sample
duration, and requires an exact envelope hash and full frame accounting from
the designated playback adapter. Uncertain cleanup refuses further turns. Capture, generation before commit, synthesis and playback use separate owned child tasks with cooperative deadlines and absolute monotonic checks; if an adapter suppresses cancellation or returns after its deadline, the operation is rejected. Owner cancellation remains cancellation even when a child fails during cleanup. Voice delivery only publishes validated current-request receipt metrics and resets timing for each attempt.
The owner closes the session in finally; no automatic replay or paid fallback.
The adapter may report a motion fault separately from valid audio drain.

Use a synthetic capture/playback and injected local client for portable CPU
tests. A real Windows/WSL implementation must separately supply private
operator UI and model/device configuration, a trusted local worker, exclusive
calibrated actuator control, measured render-clock implementation, and
controlled audio output. These application-local adapters are not shipped
with personal machine identities, proprietary voice assets, or retained
recordings. The private proof of a complete audible locally generated turn
does not qualify every host configuration. No raw owner transcript, audio,
calibration, or private machine path is required to reproduce the CPU tests.
