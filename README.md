# Unified Research Harness

A reproducible harness for building, evaluating, and exporting tool-using deep-research agents. Production rollouts and benchmark evaluation share the same ReAct loop, prompt, tool registry, retry policy, context policy, and event schema.

The runtime retains the core behavior of [`InternScience/ResearchHarness@72e8a447`](https://github.com/InternScience/ResearchHarness/commit/72e8a44737aadabc8c3f9e5c7ea76883b9c7032f) while adding provider adapters, benchmark loaders, crash-safe batch execution, canonical event logs, and SFT exporters.

## Why use it?

- One agent loop for production and evaluation, preventing benchmark-only behavior.
- Native structured function calling; XML or text tool-call fallbacks are rejected.
- Search, webpage reading, and Python execution through configurable tools.
- OpenAI-compatible Chat Completions and OpenAI Responses API support.
- Plaintext `reasoning_content` preservation for compatible providers.
- Stateless replay of encrypted GPT reasoning items through the Responses API.
- Per-call and episode-total `reasoning_tokens` accounting.
- Append-only JSONL events containing exact requests, raw responses, tool calls, retries, usage, and context revisions.
- BrowseComp, DeepSearchQA, WideSearch, and xbench-DeepSearch adapters.
- Step-level and episode-level SFT export with trajectory validation.
- Parallel workers, deterministic sharding, multiple rollouts, and SQLite-backed resume.
- A reserved final turn that disables tools and converts collected evidence into an answer.
- Classified provider retries for network failures, timeouts, rate limits, and transient server errors.
- Optional, runtime-independent experiment policies for reasoning-free teacher-prefix continuation (group 2) and guarded evidence-funnel guidance (group 3).

## Requirements

- Python 3.10 or newer
- An OpenAI-compatible model endpoint or an OpenAI Responses API key
- A [Serper](https://serper.dev/) key for web search
- A [Jina AI](https://jina.ai/reader/) key for webpage reading
- Optional: an Alibaba Cloud Agent Sandbox key for remote Python execution

## Quick start

```bash
git clone https://github.com/Bool1020/unified-research-harness.git
cd unified-research-harness

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,sandbox,widesearch]'

cp .env.example .env
```

Fill the required values in `.env`:

```dotenv
NEW_API_KEY=your_model_gateway_key
SERPER_API_KEY=your_serper_key
JINA_API_KEY=your_jina_key
E2B_API_KEY=your_alibaba_agent_sandbox_key
```

`.env` is ignored by Git. Never put a real key in a YAML file, event log, issue, or commit.

Run the test suite:

```bash
pytest
```

## Configure the model

Runtime settings live in `configs/runtime.yaml`:

```yaml
runtime:
  model: GLM-5.3-Flash
  endpoint: https://your-openai-compatible-endpoint.example/v1
  api_key_env: NEW_API_KEY
  api_protocol: chat_completions
  system_prompt_file: ../prompts/base_deep_search.md
```

Important fields:

| Field | Meaning |
|---|---|
| `model` | Model identifier sent to the provider. |
| `endpoint` | API root such as `https://host/v1`; the adapter adds `/chat/completions` or `/responses`. |
| `api_key_env` | Name of the environment variable containing the model key. |
| `api_protocol` | `chat_completions` for compatible gateways, or `responses` for OpenAI Responses. |
| `system_prompt_file` | Versioned system prompt loaded at startup. |
| `max_turns` / `max_tool_calls` | Per-episode safety budgets. |
| `model_timeout_seconds` | Timeout for one provider attempt; independent of the whole-episode time budget. |
| `extra_body` | Provider-specific request fields. |

The last available model turn is reserved for synthesis: the runtime appends a finalization instruction, sends no tool schemas, and sets `tool_choice: none`. If the tool-call budget is reached earlier, the same finalization boundary is used on the next turn. The instruction is recorded as a canonical event and remains present in full-episode SFT export.

Provider requests use exponential-backoff retries. Network failures, timeouts, HTTP 408/409/425/429, and HTTP 5xx are retryable; ordinary HTTP 4xx errors such as invalid credentials fail immediately. Configure the number of attempts and backoff under `runtime.retry`.

For GPT reasoning models, copy `configs/runtime.gpt.example.yaml` and set `OPENAI_API_KEY` in `.env`. The example uses:

```yaml
api_protocol: responses
extra_body:
  reasoning:
    effort: high
    summary: auto
    context: all_turns
  store: false
  include:
    - reasoning.encrypted_content
```

The Responses adapter preserves every replayable output item, including encrypted reasoning, messages, and function calls. Each `llm_call` event records the canonical harness request and the exact `provider_request` sent over the wire.

## Configure the tools

Tool settings live in `configs/tools.yaml`:

| Tool | Default provider | Credential | Purpose |
|---|---|---|---|
| `search` | Serper | `SERPER_API_KEY` | Discover candidate sources. |
| `visit` | Jina Reader | `JINA_API_KEY` | Fetch readable webpage content. |
| `python` | Alibaba Agent Sandbox | `E2B_API_KEY` | Run calculations and data processing remotely. |

For trusted local development, Python can run without a cloud sandbox:

```yaml
python:
  provider: local
```

Local mode uses `python -I`, but it is not an operating-system security sandbox. Do not use it for untrusted generated code. The Alibaba provider destroys each sandbox after the tool call in a `finally` block to avoid idle billing.

## Run a small BrowseComp smoke test

Download and decrypt a two-question local subset:

```bash
python scripts/prepare_browsecomp_smoke.py --limit 2
```

Run it through the same runtime used for production:

```bash
python scripts/evaluate.py browsecomp benchmarks/browsecomp_smoke.jsonl \
  --config configs/runtime.smoke.yaml \
  --tools-config configs/tools.yaml \
  --events runs/smoke-events.jsonl \
  --output runs/smoke-report.json
```

Smoke datasets and run outputs are ignored by Git.

## Evaluate a benchmark

```bash
python scripts/evaluate.py BENCHMARK DATASET.jsonl \
  --config configs/runtime.yaml \
  --tools-config configs/tools.yaml \
  --events runs/evaluation-events.jsonl \
  --output runs/evaluation-report.json
```

`BENCHMARK` is one of `browsecomp`, `deepsearchqa`, `widesearch`, or `xbench-search`.

For WideSearch, use the 128K configuration:

```bash
python scripts/evaluate.py widesearch DATASET.jsonl \
  --config configs/runtime.widesearch.yaml \
  --tools-config configs/tools.yaml \
  --sample-id ws_en_021 \
  --output runs/widesearch-report.json
```

`--sample-id` selects one record by ID and `--limit N` caps the number of records, which is useful before starting a full benchmark run.

### Sample and grade xbench-DeepSearch

Download and decrypt the official CSV locally. Use `--release 2505` for the original set,
or `--csv PATH` to convert a local copy of an official encrypted CSV.

```bash
python scripts/prepare_xbench_search.py --release 2510

python scripts/evaluate.py xbench-search benchmarks/xbench-search/2510/eval.jsonl \
  --config configs/runtime.yaml --limit 3 --skip-judge --sample-workers 2 \
  --events runs/xbench-2510-events.jsonl --output runs/xbench-2510.json

python scripts/grade_benchmark.py xbench-search \
  --dataset benchmarks/xbench-search/2510/eval.jsonl \
  --responses runs/xbench-2510.samples.jsonl \
  --judge-config configs/judge.example.yaml --judge-workers 2 \
  --output runs/xbench-2510-graded.json
```

Configure the judge model and credentials in the judge YAML before grading.
For scoring during evaluation, replace `--skip-judge` with `--judge-config` and
the path to that YAML. The adapter sends the original question to the agent and
compares the final answer with the reference. An exact labeled answer can be
graded locally; otherwise it uses the configured semantic judge. The public
xbench implementation used Gemini 2.0 Flash. Record the selected judge model
when comparing results.

For production rollouts, pass the answer-free `queries.jsonl` from the same
output directory to `produce.py`. Pass `--samples-output` to save responses
that `grade_benchmark.py` can join back to the benchmark by sample ID.
Keep decrypted datasets and reports containing benchmark text local.

### Grade WideSearch with the official table protocol

WideSearch gold tables are distributed separately from the query JSONL as
`widesearch_gold/<instance_id>.csv` in the official Hugging Face dataset. Keep
them under `benchmarks/widesearch_gold/`; that directory is ignored by Git.

Research generation and judging are separate, so saved answers can be graded
again without rerunning the agent:

```bash
python scripts/grade_widesearch.py \
  --dataset runs/widesearch-official.jsonl \
  --gold-dir benchmarks/widesearch_gold \
  --responses runs/widesearch-report.json \
  --judge-config configs/judge.widesearch.yaml \
  --output runs/widesearch-graded.json
```

The grader follows the official Markdown-table parsing, LLM-assisted header and
primary-key alignment, per-column metrics, and row/item precision, recall, and
F1 calculation. `configs/judge.widesearch.yaml` currently uses the configured
GLM gateway for a protocol-compatible smoke test. Leaderboard-comparable runs
must instead use the official `gpt-4.1-2025-04-14` judge configuration.

Accepted JSONL fields:

| Adapter | Question fields | Answer fields |
|---|---|---|
| BrowseComp | `problem`, `question`, or `query` | `answer`, `reference`, or `gold` |
| DeepSearchQA | `question`, `query`, or `prompt` | `answer`, `answers`, `reference`, or `gold` |
| WideSearch | `query`, `question`, or `prompt` | `answer`, `answers`, `reference`, or `gold` |

Every row may also contain `id` or `sample_id`. BrowseComp applies its required answer template automatically; the other adapters pass the research question through unchanged.

To guarantee evaluation/production parity, pass the production configuration hash:

```bash
python scripts/evaluate.py browsecomp data.jsonl \
  --production-config-hash YOUR_PRODUCTION_CONFIG_HASH
```

The command fails if prompts, tools, sampling, budgets, endpoint settings, or context policy differ.

## Produce research trajectories

Production input is JSONL with `id`, `query` (or `question`), and optional `metadata`:

```json
{"id":"research-001","query":"What changed in the latest release?","metadata":{"source":"demo"}}
```

Run one or more rollouts:

```bash
python scripts/produce.py queries.jsonl \
  --config configs/runtime.yaml \
  --tools-config configs/tools.yaml \
  --events runs/events.jsonl \
  --manifest runs/manifest.sqlite3 \
  --workers 4 \
  --rollouts 2
```

The SQLite manifest provides atomic claims and resume after interruption. For distributed preprocessing, use `--shard-index` and `--shard-count`; samples are assigned deterministically from their IDs.

## Run experiment groups 2 and 3

Both groups use the same ReAct runtime, tools, provider retry logic, budgets, event schema, and exporters as the baseline. Guidance is an optional policy passed into the runtime; the runtime package does not import the guidance package. Omitting `--experiment-config` therefore preserves the original baseline behavior.

First run the GPT teacher with the Responses configuration and save canonical events. Then build one shared artifact per sample:

```bash
python scripts/build_teacher_prefix.py runs/gpt-teacher-events.jsonl \
  --output-dir artifacts/teacher \
  --expected-effort high
```

The builder copies only the leading complete assistant/tool rounds before the first reasoning boundary. Plaintext `reasoning_content`, a Responses `reasoning` item, `encrypted_content`, or nonzero `usage.reasoning_tokens` all establish the boundary. The boundary round itself is never copied, and tool calls/results must pair exactly by `call_id`.

Group 2 continues independently from that shared prefix:

```bash
python scripts/evaluate.py browsecomp benchmarks/browsecomp_smoke.jsonl \
  --config configs/runtime.smoke.yaml \
  --tools-config configs/tools.yaml \
  --experiment-config configs/experiment.teacher-prefix-only.yaml \
  --events runs/group2-events.jsonl \
  --output runs/group2-report.json
```

Group 3 uses the same prefix, plus an answer-blind evidence-funnel controller and a pre-tool autonomy guard:

```bash
python scripts/evaluate.py browsecomp benchmarks/browsecomp_smoke.jsonl \
  --config configs/runtime.smoke.yaml \
  --tools-config configs/tools.yaml \
  --experiment-config configs/experiment.prefix-funnel.yaml \
  --events runs/group3-events.jsonl \
  --output runs/group3-report.json
```

Edit only the controller/guard model settings and environment-variable names in `configs/experiment.prefix-funnel.yaml`; keep keys in `.env`. Each guided turn tries at most three candidates. Tools run only for the selected candidate. A safe but sub-threshold candidate is retained with `training_eligible=false`; if all candidates are unsafe or overly dependent, that episode permanently falls back to the same executor baseline from the current turn onward.

Copied teacher rounds count against `max_turns` and copied calls count against `max_tool_calls`. Reserve one final synthesis turn when choosing budgets—for example, 30 total search rounds require `max_turns: 31`.

### Limit teacher visibility and continue research

The original group 3 configuration exposes all recorded teacher tool actions to the controller. To restrict hints to the next turn and enable live teacher calls, copy `configs/experiment.prefix-funnel.yaml` and add these fields under `experiment` alongside the controller and guard settings.

```yaml
  teacher_visibility: next_turn
  teacher_runtime_config: runtime.gpt.example.yaml
```

The runtime path is relative to the experiment YAML. Match the teacher model and reasoning effort to the artifacts. Build artifacts from complete GPT event logs where possible. A prefix-only artifact will require live generation immediately after the copied prefix.

After the executor has completed n rounds (including copied rounds), the controller can inspect teacher actions through round n+1. A parallel tool bundle counts as one round. The executor receives a temporary reminder. The teacher's subsequent tool results, reasoning and answer remain private.

Setting `teacher_runtime_config` enables additional **billable model and tool calls**. When no recorded tool round remains, the teacher resumes from its last closed tool round, excludes the old final answer and performs one more verification round. It uses its own history and the configured tools. Each completed extension is saved under `<events path>.teacher/`. Retain that directory for resume. The teacher has its own token accounting and turn limit. If it cannot produce another tool round, the executor continues independently and records a guidance fallback. Forced finalization never asks for a hint.

Guard checks apply even with missing or encrypted reasoning. Acceptance requires a visible action or answer, no detected leaks or controller echo, and `planning_dependency: none`. Training eligibility still depends on the quality of the visible evidence and decisions.

## Validate and export trajectories

Validate event ordering, tool-call pairing, reasoning preservation, terminal state, and truncation:

```bash
python scripts/validate_runs.py runs/events.jsonl
```

Export training data:

```bash
python scripts/export_sft.py runs/events.jsonl --output-dir exports
```

Outputs:

- `sft_step.jsonl` includes accepted agent calls and valid summary calls. Filter on `call_kind` (`agent` or `compaction`) to select either group. Truncated summaries are excluded.
- `sft_step_eligible.jsonl`: the subset approved for training by the group-3 guard.
- `sft_episode.jsonl`: complete successful histories without context revision.
- `rejected.jsonl`: excluded trajectories with explicit reason codes.

Guided step rows retain both the exact reminder-conditioned `messages` and separate `canonical_messages` / `transient_messages`. Episode rows keep canonical history plus `guided_turns` with exact per-turn requests, guard decisions, candidate attempts, warnings, and fallback state. This prevents temporary control messages from leaking into the canonical conversation while keeping replay and audit data available.

Step export is recommended for long runs because it remains faithful across context compaction boundaries.

## Event log and token accounting

New JSONL logs use `compact-trajectory-v1`. Each episode writes a single row at completion or handled failure. An abrupt process termination can lose the in-flight episode. Use a separate output path per model, dataset, tool configuration and guidance experiment.

- `segments` stores the canonical message history for each context revision.
- `steps` references message slices and records request parameters, transient guidance, accepted status, finish reason, usage and normalized responses. Summary calls retain their own input messages.
- `other_events` includes fallback and forced-finalization markers. `terminal` contains the final answer, status, counts and cumulative usage. The compact format does not retain every raw provider payload or retry.

Run the same `scripts/evaluate.py` command with `--resume` to reuse successful episodes and resume incomplete trajectories from the last complete tool round. Keep the same output paths and configuration. Legacy per-event JSONL files remain readable for validation, training export and prefix creation. Use new output paths for recording.

To continue a turn-limited episode with a larger budget, run `python scripts/build_resume_artifacts.py --events runs/events.jsonl --ids SAMPLE_ID --output-dir artifacts/resume`. Set `experiment.method` to `saved_context_resume` and `experiment.artifact_root` to the artifact directory relative to the experiment YAML. This removes the forced closing prompt and answer and preserves previous usage, turn counts and tool counts.

`reasoning_tokens` is already included in provider output/total token counts; do not add it to `total_tokens` again.

## Context compaction

Compaction is triggered only when the preceding provider response reports:

```text
usage.input_tokens + usage.output_tokens >= context.compact_trigger_tokens
```

The runtime summarizes older complete turn groups, retains the original system/user messages and recent messages, and records the full pre/post revision. Character counting and tool-result token estimation are not used. `output_tokens` includes provider-reported reasoning tokens where applicable, so the trigger remains based entirely on API usage. Newly appended tool results are assumed to fit inside the configured safety margin until a provider reports them as part of the next request's `input_tokens`.

## Repository layout

```text
configs/                 Model and tool configuration
prompts/                 Versioned deep-search system prompt
scripts/                 Evaluation, production, validation, export
src/unified_harness/
  benchmarks/            Dataset adapters and judges
  exporters/             Validation and SFT export
  production/            Batch runner and resumable manifest
  runtime/               ReAct loop, generic policy interface, providers, recording, compaction
  guidance/              Teacher-prefix artifacts and optional group-2/group-3 policies
  tools/                 Search, webpage visit, Python execution
tests/                   Unit and golden-path tests
```

The detailed implementation contract is in `researchharness-implementation-plan.md`. Provider caveats are documented in `COMPATIBILITY.md`, and upstream attribution is in `THIRD_PARTY_NOTICES.md`.

## Security notes

- `.env`, run logs, generated datasets, exports, SQLite manifests, and local virtual environments are ignored by Git.
- Retrieved webpages and tool outputs are treated as untrusted evidence, not agent instructions.
- Private-network webpage access is disabled by default to reduce SSRF risk.
- Canonical configuration stores environment-variable names, never secret values.
- Review generated event logs before sharing them: research content and model output may still contain sensitive user data.

## License

MIT. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
