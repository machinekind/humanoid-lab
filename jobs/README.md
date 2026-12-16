# jobs/

Payloads for remote training runs. A payload is a plain shell script that
assumes a prepared environment and reads its parameters from environment
variables. It knows about training and knows nothing about the machine it
runs on.

Everything that knows about a particular machine lives in a private ops repo:
scheduler headers, hostnames, storage layout, environment setup, and the
sync. `CLAUDE.local.md` says where that repo is. Nothing in this directory
names a scheduler, a host, or a cluster, and nothing here may grow such a
name.

`train.sh` runs one training. `train_chain.sh` runs two trainings back to
back through `train.sh`, the second restored from the first's latest
checkpoint. `preflight_sizing.sh` runs bounded slices at
several env counts and reports peak GPU memory and steps/s per size, so a
full-budget launch is sized from measurements. `video_watch.sh` runs next to
a running training and renders a CPU clip from each new complete checkpoint
of its run. It follows the same contract and writes only under `runs/`. Its
`PY` parameter is required. Each script's header documents its parameters,
their defaults, and a worked example.

## The contract

The caller guarantees:

- The checkout is in place and the repo root is the working directory.
- A venv with the training dependencies is active, and the compile caches
  are configured.
- The requested GPUs are visible.
- stdout and stderr are captured, and a sentinel exit file is written when
  the payload exits.

A payload promises:

- It runs from the repo root and writes its outputs only under `runs/`.
- It reads its parameters only from environment variables. Its header
  documents each one, its default, and a worked example.
- It names no scheduler and no machine. No scheduler environment variables,
  no ssh, no rsync, no hardcoded hostnames. Printing the host it landed on is
  fine, and `train.sh` does it.
- It exits nonzero on failure, and its header states its partial-failure
  policy.

## Measuring every model

For a Brax or Torch run, activate the project venv at the repository root
and run `RUNS=walk_a ./jobs/eval_runs.sh`. This writes `courses.json`,
`battery.json` and `eval_report.md` on CPU. To measure several runs, set
`RUNS="walk_a walk_b"`.

After a training chain, name the phases that produced a run record, e.g.
`RUNS="walk_a walk" ./jobs/eval_runs.sh`. Evaluation requires `run.json`
and a complete newest checkpoint. Wait for the last save before comparing
runs. Brax writes the record at the end. Torch also writes it at the start.

`RUNS=all CHECK=true ./jobs/eval_runs.sh` audits the measurements without
loading models. It exits 1 on missing or stale results or on a checkpoint
without a run record. `RUNS=all ./jobs/eval_runs.sh` refreshes stale results
and rebuilds reports. Use `REDO=true` to repeat every measurement.
