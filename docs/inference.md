# Inference, Search, and Online RL

This document describes the proving stack that sits on top of the canonical
dataset pipeline and the pretraining artifacts documented in
[docs/pretraining.md](/home/andrea/git/baker/atp/docs/pretraining.md:1).

## Overview

The inference side is intentionally modular:

- `InferenceRuntime`
  handles generation and scoring
- `ProofEnv`
  handles theorem loading, state transitions, and verifier-style rewards
- `SearchAlgorithm`
  handles Beam or Monte Carlo graph search
- `AdaptationSession`
  handles theorem-local online updates
- `TrajectoryStore`
  records attempts, events, and online updates

The current implementation keeps **local files as the source of truth** and
uses config-driven backend selection, matching the rest of the project.

## Runtime Abstraction

Runtime interfaces live in
[src/atp/core/interfaces.py](/home/andrea/git/baker/atp/src/atp/core/interfaces.py:1).

Two runtimes are implemented:

- `TransformersInferenceRuntime` in
  [src/atp/runtime/transformers_runtime.py](/home/andrea/git/baker/atp/src/atp/runtime/transformers_runtime.py:1)
- `VllmInferenceRuntime` in
  [src/atp/runtime/vllm_runtime.py](/home/andrea/git/baker/atp/src/atp/runtime/vllm_runtime.py:1)

Capability matrix:

| Runtime | Generate | Score | Online updates |
| --- | --- | --- | --- |
| `transformers` | Yes | Yes | Yes, if `model.mutable_adapters=true` |
| `vllm` | Yes | Mock or no-op scoring only | No |

The `vllm` runtime is intentionally marked frozen-only. If online adaptation is
enabled with `runtime.type=vllm`, the run fails fast.

## Proof Environment

The proof environment adapter is in
[src/atp/prove/dataset_env.py](/home/andrea/git/baker/atp/src/atp/prove/dataset_env.py:1).

The current production code uses `LeanDojoProofEnv` in `dataset_replay` mode.
That means:

- theorem metadata comes from `theorems.parquet`
- step transitions come from `proof_steps.parquet`
- the environment behaves like a verifier-backed state machine over canonical
  proof traces

This is the current implementation boundary for Lean integration. The wrapper is
shaped so a future native LeanDojo-v2 interactive backend can replace
`dataset_replay` without changing search or runtime code.

## Search

Search implementations live in:

- Beam:
  [src/atp/search/beam.py](/home/andrea/git/baker/atp/src/atp/search/beam.py:1)
- MCGS:
  [src/atp/search/mcgs.py](/home/andrea/git/baker/atp/src/atp/search/mcgs.py:1)

### Beam

Beam search expands the top generated tactics per frontier state, tracks:

- cumulative reward
- model score
- best action sequence
- unique visited states

Optional duplicate-state pruning is enabled through config.

### MCGS

MCGS uses a graph keyed by serialized proof states rather than a tree. This
matches the theorem-proving setting where different action sequences can reach
the same proof state.

Each node tracks:

- visits
- cumulative reward
- solved flag
- depth
- action history
- outgoing edges with prior and verifier reward

Selection uses a PUCT-style score:

- average return
- exploration bonus from the runtime prior
- loop penalty
- transition reward

This follows the search direction discussed in theorem-proving work such as
*LeanDojo: Theorem Proving with Retrieval-Augmented Language Models* and the
proof-progress-guided search motivation from *LeanProgress: Guiding Search for
Neural Theorem Proving via Proof Progress Prediction*.

## Online RL

The theorem-local adaptation session is implemented in
[src/atp/rl/online.py](/home/andrea/git/baker/atp/src/atp/rl/online.py:1).

The current implementation now separates **search** from **online loss**.

Search is selected with `search.type`:

- `beam`
- `mcgs`
- `ttt_discover`

Online loss is selected independently with `adaptation.loss_type`:

- `reinforce`
- `entropic`

That means the entropic loss can be paired with `mcgs`, and the
TTT-Discover-style archive reuse search can be swapped in or out without
changing the update rule.

### TTT-Discover-style Search

The archive reuse helper is in
[src/atp/search/ttt_discover.py](/home/andrea/git/baker/atp/src/atp/search/ttt_discover.py:1)
and uses the reusable archive in
[src/atp/search/archive.py](/home/andrea/git/baker/atp/src/atp/search/archive.py:1).

This path is inspired by *Learning to Discover at Test Time*. In particular,
the current implementation follows the paper’s high-level split between:

- a reusable archive of previously discovered states
- a PUCT-style start-state selector over that archive
- an entropic update that favors the highest-reward rollouts in a batch

This is a repo-local approximation of the paper’s method rather than an exact
reproduction of the full training stack.

### Losses

The theorem-local loss layer is intentionally small and bounded:

- one fresh adaptation session per theorem
- a temporary LoRA adapter is loaded or initialized
- only theorem-local trajectories are used
- updates can use either:
  - REINFORCE-style policy-gradient weighting
  - an entropic batch objective that favors the batch’s best rollouts
- trainable weights are reset after each theorem

For the entropic path, the implementation uses:

- adaptive inverse-temperature selection from a KL budget
- leave-one-out entropic advantages over a rollout batch
- theorem-local LoRA updates using those advantages

Regularization is applied as a simple norm penalty on trainable adapter
parameters. This keeps the theorem-local updates stable and ephemeral.

This design is informed by *Learning to Discover at Test Time*, whose core
ideas are an entropic objective and PUCT-style state reuse. The current
implementation keeps those ideas modular and swappable rather than baking them
into a single monolithic proving loop.

## Trajectory Logging

Trajectory logging lives in
[src/atp/trajectory/store.py](/home/andrea/git/baker/atp/src/atp/trajectory/store.py:1).

Each run writes:

- `attempts.parquet`
- `trajectory_events.parquet`
- `online_updates.parquet`
- optional `trajectory_blobs/events.jsonl`
- `summary.json`

`attempts.parquet` stores theorem-level run summaries.

`trajectory_events.parquet` stores search expansions, including:

- selected action
- reward
- done flag
- prompt
- serialized state hash
- verifier metadata

`online_updates.parquet` stores theorem-local update batches, including:

- trigger type
- batch size
- loss
- average reward
- update count

The export helper can turn trajectories back into supervised examples:

- positive-reward events become `next_tactic`
- negative-reward events become `repair`

That export path is available through the `traj export_examples` CLI command and
through `experiment run`.

## Orchestration

Inference orchestration lives in
[src/atp/prove/orchestrator.py](/home/andrea/git/baker/atp/src/atp/prove/orchestrator.py:1).

Main entry points:

- `run_proving(...)`
- `evaluate_proving_run(...)`
- `run_experiment(...)`
- `run_online_rl(...)`

CLI commands:

- `python -m atp.cli prove run`
- `python -m atp.cli prove eval`
- `python -m atp.cli rl online_prove`
- `python -m atp.cli traj export_examples`
- `python -m atp.cli experiment run`

## Config Groups

Inference-related config groups:

- `conf/runtime/`
- `conf/proof_env/`
- `conf/search/`
- `conf/adaptation/`
- `conf/trajectory/`
- `conf/experiment/`

Reference experiment configs:

- [conf/experiment/gemma_hf_qlora_beam_eval.yaml](/home/andrea/git/baker/atp/conf/experiment/gemma_hf_qlora_beam_eval.yaml:1)
- [conf/experiment/gemma_hf_qlora_mcgs_eval.yaml](/home/andrea/git/baker/atp/conf/experiment/gemma_hf_qlora_mcgs_eval.yaml:1)
- [conf/experiment/gemma_hf_qlora_online_rl.yaml](/home/andrea/git/baker/atp/conf/experiment/gemma_hf_qlora_online_rl.yaml:1)
- [conf/experiment/gemma_vllm_frozen_eval.yaml](/home/andrea/git/baker/atp/conf/experiment/gemma_vllm_frozen_eval.yaml:1)

## Testing Scope

The implemented tests cover:

- mutable vs frozen runtime capability gating
- beam search solving and duplicate pruning
- MCGS node merging and solve behavior
- theorem-local online update counting and reset
- entropic loss behavior and archive reuse selection
- `mcgs + entropic` and `ttt_discover + entropic` smoke coverage
- trajectory parquet outputs and export to supervised examples
- end-to-end proving and online-RL smoke runs on fixture data

## Current Limits

- native LeanDojo-v2 interactive proving is not implemented yet
- `vllm` scoring is not implemented beyond mock-mode coverage
- online RL remains single-theorem and lightweight; it is not a full PPO/GRPO
  system
- distributed rollouts are not part of v1

Those limits are intentional. The current code prioritizes modularity, stable
artifacts, and a clean path from frozen proving to online theorem-local
adaptation.
