# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository scope

MobiAgent is a multi-module repo for mobile GUI agents:
- **Online execution**: `runner/` (ADB/Harmony device control + planner/decider/grounder orchestration)
- **Action-memory acceleration**: `agent_rr/`
- **Offline verification benchmark**: `MobiFlow/` (DAG-based trace verifier)
- **Data pipeline**: `collect/` (collection/annotation/processing)
- **Inference service wrapper**: `deployment/`
- **On-device Android runtime**: `phone_runner/`

## Common setup commands

From repo root:

```bash
# Minimal deps for runner-only workflow
pip install -r requirements_simple.txt

# Full deps for full pipeline
pip install -r requirements.txt
```

AgentRR-only environment:

```bash
pip install -r agent_rr/requirements-agentrr.txt
```

## Common run commands

### 1) Main MobiAgent runner (single-task / task list)

```bash
python -m runner.mobiagent.mobiagent \
  --service_ip <ip> \
  --decider_port <port> \
  --planner_port <port>
```

Useful flags used in this repo:
- `--task_file <path>`: task list JSON (default `runner/mobiagent/task.json`)
- `--e2e`: use end-to-end model, skip grounder calls
- `--device Android|Harmony`
- `--user_profile on|off`
- `--use_graphrag on|off`
- `--use_experience`

### 2) Multi-task executor

```bash
python -m runner.mobiagent.multi_task.mobiagent_refactored \
  --service_ip <ip> \
  --decider_port <port> \
  --grounder_port <port> \
  --planner_port <port> \
  --task "<multi-step task>"
```

### 3) Deployment service (FastAPI wrapper)

```bash
python deployment/server.py \
  --port 22334 \
  --planner_url http://<host>:<port>/v1 \
  --decider_url http://<host>:<port>/v1 \
  --grounder_url http://<host>:<port>/v1
```

### 4) MobiFlow DAG verifier

Run from `MobiFlow/` directory:

```bash
python -m avdag.verifier task_configs/taobao.json <trace_folder>
```

Universal test runner examples:

```bash
python MobiFlow/universal_test_runner.py MobiFlow/task_configs/taobao.json
python MobiFlow/universal_test_runner.py MobiFlow/task_configs/taobao.json type3
python MobiFlow/universal_test_runner.py MobiFlow/task_configs/taobao.json type3:150
```

### 5) AgentRR experiment flow

```bash
python -m agent_rr.train.prepare_data --task both --train_path <train_out> --test_path <test_out>
python agent_rr/run_experiment.py --data_path <test_split> --embedder_path <embedder> --reranker_path <reranker> --ditribution <uniform|power_law>
```

## Testing, linting, build notes

- No repo-wide `Makefile`, `pytest.ini`, `tox.ini`, `ruff`/`flake8` config was found at root.
- Testing is mainly script-driven (not a single centralized test command).
- For targeted validation, prefer running module-specific scripts (e.g., `MobiFlow/universal_test_runner.py`, `agent_rr/run_experiment.py`).

## High-level architecture (important for edits)

### Runner execution pipeline (`runner/mobiagent/`)

Core flow in `runner/mobiagent/mobiagent.py`:
1. Connects to OpenAI-compatible endpoints (decider/grounder/planner).
2. Uses `Device` abstraction (`AndroidDevice` via `uiautomator2`, `HarmonyDevice` via `hmdriver2`).
3. For each task, decides single-stage vs multi-stage strategy.
4. Executes action loop (`click/input/swipe/wait/done`) and persists artifacts/logs under `runner/mobiagent/data/`.

Key design point: planner/decider/grounder are **separate model roles**, but all accessed via OpenAI-compatible clients.

### Multi-stage planning (`runner/mobiagent/multi_task/`)

`mobiagent_refactored.py` orchestrates:
- Task decomposition into subtasks
- Per-subtask app launch + execution
- Artifact extraction from subtask outputs
- State checkpointing (`state.json`, `plan.json`) for iterative progression

### Service-side action API (`deployment/server.py`)

FastAPI `/v1` endpoint:
- Chooses app (direct app-name match or planner classification)
- Produces decider action from screenshot+history
- Resolves click targets via grounder bbox
- Returns normalized action JSON to caller

### Offline verification benchmark (`MobiFlow/avdag/`)

Important cross-file model:
- `loader.py` loads task specs (YAML/JSON)
- `dag.py` builds dependency graph with dual semantics:
  - `deps`: AND dependencies
  - `next`: OR path transitions
- `verifier.py` performs path-aware frame matching and success evaluation
- `conditions.py` registry handles checker types (`text_match`, `regex_match`, `icons_match`, `escalate`, `juxtaposition`, etc.)

This is the evaluation core used to judge whether task traces satisfy milestone DAG constraints.

## Data and config conventions

- Runner default task file: `runner/mobiagent/task.json`
- Runner default outputs: `runner/mobiagent/data/`
- MobiFlow task configs and icon templates: `MobiFlow/task_configs/`
- User profile / memory-related runtime config is `.env`-driven (Milvus/Neo4j/OpenAI-compatible endpoint), with command-line switches controlling behavior.

## External instruction files check

- No `.cursorrules`, `.cursor/rules/`, or `.github/copilot-instructions.md` found in this repository.
