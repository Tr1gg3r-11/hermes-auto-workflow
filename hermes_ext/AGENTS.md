# Skill validation and trajectory-to-code

This local extension implements the six stages in `../../修改.md` against this
checkout's current turn loop and skill manager. It adds no model tool schemas
and does not modify cached system prompts.

## Configuration

All paths are relative to the active profile's `get_hermes_home()`. Add the
following section to that profile's `config.yaml`:

```yaml
hermes_ext:
  mode: full                 # baseline | sandbox_only | full
  trace: true
  auto_distill: false        # true: run registered recipes asynchronously
  sandbox_image: hermes-sandbox:latest
  timeout: 30                # seconds, 1..300
  min_hits: 3                # at least 3 consecutive successful occurrences
  max_attempts: 3            # bounded repair attempts, 1..3
  require_tests: true        # executable Python skills need behavior tests
  max_trace_chars: 32000
  # workspace: /absolute/read-only/input/directory
```

Without this section the extension is disabled (`baseline`, tracing off).
`baseline` bypasses admission and distilled routing; `sandbox_only` enables
admission; `full` additionally mines candidates and enables validated routes.
Existing write approvals, security scanning and skill locks are retained.

On this server, use the exports in `/mnt/18T/zengjinglin/agent/run_hermes.sh`:
`HERMES_HOME=/mnt/18T/zengjinglin/agent/hermes-agent/hermes-dev-data` and
`HERMES_RUNTIME_DIR=$HERMES_HOME/tools`, with the supplied PyPI index values.
Run commands from the checkout under its activated or PM-managed environment.
Do not run the startup script's interactive `hermes` command to prepare automation.

## Build and check

```bash
docker build -t hermes-sandbox:latest -f docker/Dockerfile.sandbox .
python -m hermes_ext doctor
python -m hermes_ext mine
python -m hermes_ext validate /absolute/path/to/a/skill
```

Containers run as uid 1000, with no network, read-only root and input mounts,
no capabilities, no-new-privileges, resource limits, and temporary scratch space.
The launcher removes its named container even after timeout. It never mounts
Docker's socket or forwards host credentials. Missing Docker/image is a failed
validation, never permission to execute code on the host.

## Skill admission

`skill_manage` single writes and `operations` batches run native handlers in a
context-local staging namespace under `skills_staging/`. Only the complete
candidate is validated. Submit script and tests together in an operations batch;
place tests in `scripts/tests/test_*.py` (an already supported native subdirectory).
Python syntax is checked, then pytest assertions run. Documentation-only skills
receive structural checks; this is not proof that prose instructions work.

Failed validation preserves the live skill and staging diagnostics. Model repair
attempts are bounded per skill per turn. Successful promotion preserves the old
directory until replacements complete and rolls back on promotion failure.
Individual renames are atomic; readers do not have a filesystem-wide atomic view
of a multi-skill batch. Symlinks, special files, oversized skills and cross-device
promotions are refused. Staging is private and failed snapshots are retained for
inspection; remove old failed snapshots during ordinary profile maintenance.

## Mining, distillation and runtime

`traces/trajectories.jsonl` records sanitized args/results, tool duration, outcome,
task IDs, final response and per-turn token deltas. Operational completion is not
an independent correctness verdict. Truncated and failed chains cannot become
candidates. `traces/candidates.json` is refreshed after full-mode turns. Failure
resets a signature's streak; unrelated signatures do not reset one another.
The miner considers the newest 10,000 records, retaining up to 20 examples per chain.

Provide trusted JSON replay cases, each with `query`, `expected_stdout`, and an
optional `files` mapping of relative UTF-8 input filenames to contents. Cases must
cover at least three traced tasks, at least two distinct historical queries, and
one independent holdout query. Select a narrow literal template with named slots:

```bash
python -m hermes_ext distill json-summary \
  --signature 'read_file -> terminal' \
  --template 'Summarize JSON records: {payload}' --cases cases.json
```

Code generation uses Hermes's existing auxiliary model/provider routing
(`auxiliary.distillation` may override it) and existing credentials. No new API-key
environment variables are required. The LLM sees training cases and sanitized
traces; holdout answers are withheld from the generation/repair prompt. The trusted
pytest suite and separate read-only replay executions must both pass. Only then
are `scripts/distilled_run.py`, its tests, SKILL.md and a profile-local receipt
published. Independent replays and runtime mounts exclude test-answer directories.
A receipt records the script and runtime-package digests and successful replay count;
changes to imported helper files also suspend the fast path.

Full mode routes matching **fresh, text-only turns** through the verified script,
then uses Hermes's normal finalizer/persistence path. Ambiguous/unmatched templates,
turns with conversation history, and scripted preludes use native reasoning.
Scripts take `--query` and `--data-dir`; execution is deterministic, offline and
read-only. Network/API orchestration and workflows with host mutations must keep
using native tools. Input-data access requires an explicitly configured workspace.
Runtime error, timeout or changed script suspends the receipt and continues the
native loop in the same turn. Subsequent successful native traces support another
distillation. `python -m hermes_ext execute QUERY` also provides native fallback.

For unattended distillation/re-distillation, register the trusted template and
replay cases once with `python -m hermes_ext register-job NAME --template TEMPLATE
--signature SIGNATURE --cases cases.json`. Then enable `auto_distill: true` or run
`python -m hermes_ext pipeline` periodically. The background worker inherits the
owning profile context, serializes jobs per profile, skips active receipts and
does not retry unchanged examples indefinitely. With no registered recipes it
makes no model calls. Automatic synthesis cannot manufacture a trustworthy
correctness oracle, so unattended recipes must have operator-supplied cases.

## Evaluation

```bash
python eval/run_ablation.py --modes baseline sandbox_only full --tasks eval/tasks_40.jsonl
```

The 40 starter tasks cover structured records, logs, cross-file extraction and
repository metadata. Each has an independent expected output. The runner uses a
fresh agent per task and reports actual success, tokens, latency, fallback count
and distilled hits; it does not invent expected percentage improvements. Train
and register workflows on separate examples before comparing full mode. Live
evaluation uses the configured model and may incur its normal API costs. Keep
training examples separate from evaluation/holdout cases. The starter dataset is
an offline smoke benchmark, not evidence of general API orchestration reliability.
