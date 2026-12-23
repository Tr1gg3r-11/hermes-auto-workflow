# Automatic workflow learning for Hermes

This extension learns repeated tasks during normal use. It supports multi-tool
orchestration, local and remote file processing through native tools, API/network
requests, file writes, ordinary Python control flow, and recorded recovery branches.
It adds no model tools and does not mutate a conversation's cached system prompt.

## Normal flow

1. Record the user request, native tool names/arguments/results, completion status
   and answer. Sensitive data are redacted; incomplete or oversized records stay native.
2. Group similar standalone requests locally. At the default threshold, collect
   three successful tasks for training and a fourth independent task for validation.
3. Infer a narrow typed route and generate Python automatically. No registration,
   cases.json, special chat command or additional fee confirmation is required.
4. Generate pytest fixtures from historical interactions. Validate in Docker, then
   independently replay every call against host-held fixtures with test files removed.
5. Publish only after all checks pass. Later matching requests in the same chat may
   use the program, fetching current data and dispatching native tools as needed.

Automatic discovery/code generation uses the configured Hermes auxiliary model
(`auxiliary.distillation`) and its usual credentials and charges. Developer live-model
verification requires the user's separate approval. Offline tests use model fixtures,
real Docker, real native file tools and a local HTTP service, without paid model calls.

## Two execution engines

- `workflow`: generated `run(query, params, call_tool)` functions orchestrate native
  tools. Python functions, loops, conditionals and stdlib transformations are supported.
  `call_tool(name, args)` returns parsed JSON or the raw text result. Available tools
  are the validated workflow's observed tools intersected with the current conversation's
  enabled tools. File processing and APIs can also use native terminal/execute_code or
  installed connector tools; orchestration itself needs no new credentials or dependencies.
- `script`: the earlier optimization for pure deterministic calculations and captured
  local read-only inputs. Its narrower file snapshots and standalone-cell checks apply
  only to this engine. They no longer exclude a task from workflow learning.

Workflow code runs in an offline, non-root Docker container with no host filesystem
or credential mounts. The interactive broker sends each requested operation through
Hermes's existing `run_scripted_prelude` / `run_tool_round`. Native authorization,
policy checks, hooks, enabled-tool checks, task/backend routing, persistence-before-
execution and UI events remain active. No extra distillation approval is introduced.
A hosted or SSH task's files remain on that backend; the program accesses them via
its native tools rather than resolving their paths against the host.

Current workflow execution limits: 100 tool calls, 1 MiB per protocol message, 64 KiB
of diagnostics, existing Docker resource limits and a configured compute timeout.
Native tools retain their own timeouts; waiting for a tool or its existing approval
is excluded from the orchestration compute budget. Orchestration calls are sequential.

## Tests and failure handling

Historical tool arguments and responses are the replay fixtures. The generator sees
training samples only. The held-out task/answer is withheld from both discovery and
generation/repair prompts. Replays compare tool names, arguments, call order and final
answers. Python code arguments are compared by AST; shell quoting is normalized.

During validation, API requests and writes receive recorded responses: fixtures never
reissue real side effects. Independent host-controlled replays strip the candidate's
test files and disclose a response only after the correct corresponding request.
A candidate cannot pass merely by opening its own cases.json. These checks establish
agreement with observed behavior, not an independent proof that native answers were
correct or that every future branch will succeed.

At runtime every tool fetches current inputs/responses. The script/runtime bundle is
checked against its publication receipt. Unexpected failures suspend the workflow and
return to native reasoning in the same turn. Already executed calls/results remain in
the native transcript: the program is not automatically restarted and external effects
are not rolled back. Native policy halts, persistence failures and user interrupts are
honored. Temporarily disabled tools cause native fallback without disabling the receipt.
After enough new successful examples and the retry interval, learning can try again.

## Configuration

All state belongs to the active profile's `get_hermes_home()`:

```yaml
hermes_ext:
  mode: full                    # baseline | sandbox_only | full
  trace: true
  auto_distill: true
  auto_discover: true
  workflow_distill: true
  min_hits: 3                    # training tasks, plus one held-out task
  max_attempts: 3                # generation/repair attempts, maximum 3
  learning_retry_seconds: 3600
  learning_jobs_per_run: 1
  sandbox_image: hermes-sandbox:latest
  timeout: 30                   # orchestration compute seconds; tools own their timeouts
  require_tests: true
  max_trace_chars: 32000         # per captured query/result/argument limit
```

The default without an extension section remains baseline/off. `full` enables routing
and learning; `sandbox_only` enables skill admission. `mode_scope` evaluation disables
background generation. Setting `workflow_distill: false` restricts automatic candidates
to the older offline engine. Background workers copy profile context, serialize per
profile, coalesce pending turns and skip active/unchanged attempts. Earlier rejected
jobs may be reconsidered once after the learning revision changes.

Local repetition detection examines up to 2,000 records within the newest 16 MiB.
It normalizes variable-looking values and uses textual similarity; it does not yet
perform a semantic embedding search. Inferred literal templates and parameter types,
not fuzzy similarity, decide runtime reuse. Ambiguous matches, missing context and
unreplayable tasks continue through native reasoning.

## Observability and generated files

Status messages begin with `[自动学习]`: discovery, generation/validation, readiness,
reuse or fallback. Durable events are in `traces/learning_events.jsonl`.
Local gateway viewers receive background learning messages on the originating session's
event stream, including after the triggering turn has ended. These messages carry no
execution identity, do not enter model history, and cannot move to a cached agent's next
session. Retired/replaced sessions are not revived. Reuse messages remain ordinary in-turn
status. Restart the owning gateway after updating this wiring; reconnecting a viewer alone
does not reload Python code in the running gateway.

```bash
python -m hermes_ext status       # read-only; no model call
python -m hermes_ext doctor       # Docker/config check; no model call
```

`status` shows automatic settings, active engines, candidates, recent events and each
recent task's workflow eligibility. A legacy `replay_block_reason` concerns the offline
script engine; `workflow_eligible: true` allows the broader tool workflow.

Artifacts under HERMES_HOME:

```text
skills/distilled/auto-<id>/scripts/distilled_run.py
skills/distilled/auto-<id>/scripts/tests/test_distilled_contract.py
skills/distilled/auto-<id>/scripts/tests/cases.json
distilled/auto-<id>.json
distillation_jobs/automatic/auto-<id>.json
traces/trajectories.jsonl
traces/learning_events.jsonl
```

A reused workflow records `mode=distilled` and its real tool steps. Unlike the pure
calculation fast path, its tool list is not empty. Main-model orchestration may use
zero tokens while native tools or auxiliary features still incur their usual costs.

## Skill admission and legacy interfaces

Existing `skill_manage` single/batch operations retain the staging, Docker validation,
repair limits and rollback behavior. Submit executable scripts and their tests together.
Failed validation does not replace the live skill. Only individual renames are atomic;
multi-skill batches are not a filesystem-wide atomic transaction.

Advanced callers may still use `distill`, `register-job`, `pipeline`, `validate` and
`execute`. `pipeline`, `distill` and `execute` may call configured models; `status` and
`doctor` do not. `eval/run_ablation.py` retains independent task-answer checks; live
benchmarking is a separately approved developer test, not part of the offline results.

On this server keep the exports in `/mnt/18T/zengjinglin/agent/run_hermes.sh`, including
HERMES_HOME, HERMES_RUNTIME_DIR and its PyPI index settings. Restart Hermes after updating
code. No change to the startup script or new environment variable is required.
