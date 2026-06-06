# World Cup 2026 JEPA Football Foundation Model

This repository scaffolds a football world-model pipeline for FIFA World Cup 2026.

The core design constraint is simple:

1. Store observations, not hand-coded football conclusions.
2. Reconstruct the football world strictly before each fixture kickoff.
3. Train a JEPA-style predictor on latent future match states.

The current repository focuses on the parts that must be correct first:

* project layout and packaging
* raw-ingestion interfaces
* normalized SQLite schema
* temporal cutoff enforcement
* JEPA training-sample generation
* PyTorch JEPA training, EMA target encoding, and decoder supervision
* checkpoint persistence, held-out evaluation, and rollout diagnostics

The training stack now runs end to end locally: normalize raw payloads, generate samples,
tensorize them, train a JEPA predictor, fit lightweight outcome decoders, save a
checkpoint, score a temporal holdout split, and write ordered rollout summaries.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
worldcup-jepa init-db
python -m pytest
```

This project requires Python `3.11+`.

## Principles

* No manual chemistry or cohesion scores.
* Club data exists to describe player state, not to predict club fixtures.
* Every training sample must be reconstructable from data known before kickoff.
* Temporal leakage prevention is a first-order requirement, not a cleanup task.

## Codebase Summary

This repository is an end-to-end pipeline for building a football world model around
World Cup fixtures.

At a high level, it does four things:

1. Fetch and store raw API-Football payloads without throwing information away.
2. Normalize those payloads into a queryable SQLite schema.
3. Reconstruct pre-match world state and post-match outcome state to create JEPA samples.
4. Train and evaluate a latent predictor that maps pre-match context to future match outcome embeddings.

The project is organized so each stage is explicit and testable. The database layer
does storage, the normalization layer converts vendor payloads into stable tables, the
state and training-data layers build learning examples, and the model/training layers
turn those examples into a JEPA training loop plus decoder-based evaluation.

## How It Works

The current flow is:

1. `ingestion/` calls API-Football endpoints and stores raw JSON payloads under `data/raw/`.
2. `db/raw_payloads.py` registers those payload files in SQLite so they can be replayed later.
3. `normalization/` converts raw payloads into normalized tables such as `matches`, `players`,
   `appearances`, `player_match_stats`, `team_match_stats`, `standings`, and availability records.
4. `state/` rebuilds the football world around a fixture:
   * `build_world_state.py` gathers only records known before kickoff
   * `build_game_context.py` captures the fixture-level conditioning data
   * `build_outcome_state.py` captures the completed-match target state
5. `training_data/generate_samples.py` packages those three pieces into temporally valid
   JEPA samples and persists them in both SQLite and JSON form.
6. `training_data/tensorize.py` converts structured samples into PyTorch tensors for
   teams, players, summary features, game context, and outcome targets.
7. `models/` encodes world state and outcome state into latent representations, conditions
   on the match context, and predicts a future latent instead of reconstructing raw data.
8. `training/train_jepa.py` trains the predictor with an online encoder plus EMA target encoder.
9. `training/train_decoders.py` trains lightweight supervised heads on top of the predicted latent.
10. `evaluation/` scores held-out samples with accuracy, NLL, Brier score, RMSE, and calibration summaries.
11. `simulation/rollout.py` produces ordered rollout diagnostics over future samples.
12. `experiments/local_experiment.py` ties the full pipeline together into one local run.

## Package Guide

`src/worldcup_jepa/config/`
: Environment loading and path configuration.

`src/worldcup_jepa/db/`
: SQLite schema, sessions, upserts, and raw payload registration.

`src/worldcup_jepa/ingestion/`
: API-Football client plus endpoint-specific ingestion commands for fixtures, players,
  lineups, injuries, statistics, squads, player stats, and standings.

`src/worldcup_jepa/normalization/`
: Pure normalization logic plus persistence wrappers that upsert normalized rows into SQLite.

`src/worldcup_jepa/state/`
: Temporal world reconstruction. This is where leakage prevention matters most.

`src/worldcup_jepa/training_data/`
: Training-sample generation, dataset loading, batch iteration, and tensorization.

`src/worldcup_jepa/models/`
: Transformer-style entity pooling, game conditioning, latent predictor, outcome encoder,
  and decoder heads.

`src/worldcup_jepa/training/`
: JEPA loss, EMA target updates, trainer loops, decoder training, and checkpoint save/load.

`src/worldcup_jepa/evaluation/`
: Calibration utilities, decoder evaluation metrics, and representation diagnostics.

`src/worldcup_jepa/simulation/`
: Rollout-style prediction summaries and tournament/match simulation scaffolding.

`src/worldcup_jepa/experiments/`
: High-level orchestration for local end-to-end experiments.

## What Is Implemented

The repository is no longer just scaffolding. The current working slice includes:

* raw ingestion and raw payload registration
* normalization pipelines for fixtures, players, lineups, injuries, player stats,
  team statistics, squads, and standings
* temporal world-state and outcome-state builders
* single-match and batch JEPA sample generation
* tensorization into PyTorch-ready batches
* transformer-based world and outcome encoders
* game-context conditioner and latent predictor
* JEPA training with an EMA target outcome encoder
* decoder training for win/draw/loss, expected goals style outputs, and goal difference
* checkpoint save/load for trainer, EMA target encoder, decoders, and metadata
* held-out evaluation with calibration summaries
* rollout summaries over ordered future samples
* CLI coverage for the full local experiment path
* test coverage across ingestion, normalization, temporal cutoff enforcement, models,
  training, evaluation, checkpointing, and rollout diagnostics

## What We Added Recently

The latest build-out completed the first usable training and experiment path:

* replaced placeholder model wiring with working PyTorch JEPA modules
* added dataset-driven JEPA training over persisted samples
* added EMA target-encoder updates inspired by JEPA-style training
* added decoder supervision on top of predicted latents
* added checkpoint roundtrips
* added temporal holdout evaluation and calibration metrics
* added ordered rollout summaries
* exposed all of that through `run-local-experiment`

## Repository Layout

```text
src/worldcup_jepa/
  config/
  ingestion/
  db/
  normalization/
  state/
  training_data/
  models/
  training/
  simulation/
  evaluation/

data/
  raw/
  normalized/
  states/
  training_samples/

tests/
```

## Current CLI

```bash
worldcup-jepa init-db
worldcup-jepa ingest-players --team-id 123 --season 2026
worldcup-jepa ingest-lineups --fixture-id 456
worldcup-jepa ingest-injuries --fixture-id 456
worldcup-jepa ingest-player-stats --fixture-id 456
worldcup-jepa ingest-squads --team-id 123
worldcup-jepa ingest-statistics --fixture-id 456
worldcup-jepa ingest-standings --league 1 --season 2026
worldcup-jepa normalize-fixtures
worldcup-jepa normalize-injuries
worldcup-jepa normalize-player-stats
worldcup-jepa normalize-players
worldcup-jepa normalize-squads
worldcup-jepa normalize-lineups
worldcup-jepa normalize-statistics
worldcup-jepa normalize-standings
worldcup-jepa normalize-all
worldcup-jepa generate-sample --match-id <source_id>
worldcup-jepa generate-samples --competition-id <source_id>
worldcup-jepa run-local-experiment --competition-id <source_id> --sample-limit 32 --jepa-epochs 2 --decoder-epochs 2
worldcup-jepa ingest-fixtures --from-date 2024-01-01 --to-date 2024-01-31
```

## Recommended Entry Point

If you want to understand the repository from the outside in, read it in this order:

1. `README.md`
2. `src/worldcup_jepa/cli.py`
3. `src/worldcup_jepa/experiments/local_experiment.py`
4. `src/worldcup_jepa/training_data/generate_samples.py`
5. `src/worldcup_jepa/training_data/tensorize.py`
6. `src/worldcup_jepa/models/`
7. `src/worldcup_jepa/training/`
8. `src/worldcup_jepa/evaluation/` and `src/worldcup_jepa/simulation/rollout.py`
9. `tests/`

## Setup Notes

If your shell still resolves `pytest` from a global install after activating the virtual
environment, use module form explicitly:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

That avoids picking up a system `pytest` bound to an older interpreter such as Python 3.9.

## Near-Term Build Order

1. Backfill larger historical raw payload coverage under `data/raw/`.
2. Expand normalized match context with richer squad, injuries, and stat coverage.
3. Train JEPA and decoder heads on larger persisted sample batches.
4. Add evaluation loops and forecast-quality metrics.
5. Extend the one-step latent predictor toward multi-step world rollouts.

## JEPA Design

The current modeling layer follows the same broad split used in JEPA-style systems:

* encode context into latent tokens
* condition a predictor on the task context
* predict a target latent instead of reconstructing raw observations

The implementation here was shaped by:

* `facebookresearch/jepa`: separate encoder and predictor roles, latent-space training objective, and regularized representation learning
* `lucas-maes/le-wm`: compact transformer-based latent world-model structure with a clean predictor path

This repository does not copy code from those projects. It borrows the architecture pattern:

* transformer-style pooling over entity tokens for `world_state` and `outcome_state`
* explicit game-conditioning block that reads the home and away team latents
* residual latent predictor
* JEPA loss on predicted vs target outcome embeddings

## Local Experiment Artifacts

`worldcup-jepa run-local-experiment ...` now writes:

* `samples/*.json`: persisted training samples used for the run
* `experiment_checkpoint.pt`: JEPA weights, EMA target encoder, and decoder weights
* `experiment_summary.json`: normalization counts, train/holdout split sizes, loss history, and holdout metrics
* `rollout_summary.json`: ordered future-sample predictions with per-step probabilities and latent norms
