# RoboLab · Agent Guide

Isaac Lab simulation and evaluation benchmark (`origin`: `AtticusZeller/RoboLab`; `upstream`: `NVlabs/RoboLab`). See [README.md](README.md) for setup and quickstart, [docs/README.md](docs/README.md) for full documentation, and [CONTRIBUTING.md](CONTRIBUTING.md) for upstream contribution rules.

## Boundaries

- Keep `robolab/` simulation-only: run external VLA servers, motion planners, training stacks, and real-robot drivers in separate environments or repositories over RPC/WebSocket.
- Import `cv2` before `isaaclab`, and initialize `AppLauncher` before importing `robolab.core.*` runtime modules; keep CLI parsing free of Isaac imports (`robolab/eval/runner.py`).
- Install `isaac50` (Python 3.11), `isaac51` (Python 3.11), and `isaac60` (Python 3.12) in separate venvs; never compare contact-rich metrics across PhysX versions.
- Restrict `--enable-gt-state` (`robolab/eval/gt_state.py`), `world_state`, and `SubtaskCompletionRecorderTerm` to explicit privileged collection entry points; never pass privileged state into evaluated policy inputs.
- Preserve `robolab/tasks/benchmark/` (RoboLab-120): place custom objects under `assets/objects/<suite>/` (relative USD paths + `object_catalog.json` entry) and custom tasks under `robolab/tasks/<suite>/` (`--task-dirs`).
- Follow the frame contract ([docs/frames.md](docs/frames.md)): env-local positions, world-frame `(w, x, y, z)` quaternions, and `EEF_OFFSET_ROT` when commanding `eef_frame` via `DroidIKActionCfg` (`examples/run_abs_ik_demo.py`).
- Keep `robolab/core/` changes backward-compatible; add Apache-2.0 SPDX headers to new Python files, sign off upstreamable commits (`git commit -s`), track binary/USD/media assets in Git LFS, and never commit `output/` or credentials.

## Module Map

| Path | Owns / Interfaces |
|---|---|
| `assets/` | LFS objects (`objects/object_catalog.json`), fixtures, settled `.usda` scenes (relative paths, no robot/lighting), robots, and backgrounds; consumed by `robolab/tasks/` and `robolab/core/environments/`. |
| `robolab/scene_gen/` | Programmatic/LLM scene generation (`llm_scene_gen/`) building `.usda` layouts from `base_empty.usda` and `object_catalog.json`. |
| `robolab/tasks/` | Robot-agnostic `Task` definitions (`benchmark/` = RoboLab-120; custom suites in sibling folders) built on `robolab/core/task/` predicates and subtasks. |
| `robolab/robots/`, `robolab/variations/` | Embodiment configs (`droid.py`, `franka.py`, `kinova_gen3.py`), joint-position and EEF IK actions, plus camera, lighting, and background presets. |
| `robolab/core/` | Simulation runtime: `environments/`, `task/`, `actions/`, `events/`, `observations/`, `sensors/`, `logging/`, `export/` (LeRobot v3.0), `replay/`, `metrics/`, and `world/`. |
| `robolab/registrations/` | Gymnasium registrations composing tasks × robots × action spaces (`droid/` jointpos, `abs_ik`, `rel_ik`, variations; `kinova/`). |
| `robolab/eval/` | Policy-agnostic evaluation loop (`runner.py`, `episode.py`, `InferenceClient`, `gt_state.py`, `sim_service.py`, `adapters/`, WebSocket transport) invoking `robolab/core/`. |
| `policies/` | Policy clients and runners subclassing `InferenceClient` (`pi0_family/`, `ai_native/{common,direct_api,agentic,orchestrated}/`, `cosmos3/`, `gr00t/`, `dreamzero/`, `volo/`); add new backends under `policies/<name>/`. |
| `scripts/`, `examples/`, `analysis/`, `dashboard/` | Standalone CLIs (`preflight_tasks.py`, `convert_to_lerobot.py`), IK/init-pose demos, result aggregators, and `robolab-dashboard`. |
| `skills/`, `tests/` | Bundled `agentskills.io` workflows and pytest suite (`conftest.py` launches headless Isaac Sim once per session). |

## Gate Commands

Run inside the active Isaac stack venv (`export OMNI_KIT_ACCEPT_EULA=Y` on first non-test run):

| Check | Command |
|---|---|
| Import lint | `uv run ruff check .` |
| Install and sim test suite | `uv run pytest tests/` |
| Non-policy task preflight | `uv run python scripts/preflight_tasks.py --task <TaskName> --headless` |
| Absolute IK / `eef_frame` smoke | `uv run python examples/run_abs_ik_demo.py --task <TaskName> --headless` |
| Initial-pose randomization audit | `uv run python examples/check_init_pose.py --headless --task <TaskName> --task-dirs <suite> --init-pose-noise 0.1` |
| LeRobot v3.0 export | `uv run python scripts/convert_to_lerobot.py --input <output_dir> --output <lerobot_dir>` |
| LFS and diff hygiene | `git lfs status && git diff --check` |

## Workflow Hooks and Entry Points

- **Bundled skills** ([skills/README.md](skills/README.md)): use [robolab-scenegen](skills/robolab-scenegen/SKILL.md) for `.usda` scenes, [robolab-taskgen](skills/robolab-taskgen/SKILL.md) for `Task` files, [robolab-init-pose-check](skills/robolab-init-pose-check/SKILL.md) before using `--init-pose-noise` on new or edited scenes/tasks, and [robolab-github-pr](skills/robolab-github-pr/SKILL.md) for PR checks.
- **Global workflow skills**: follow `plan-issue`, `ship-issue`, and `verify-pr` against `-R AtticusZeller/RoboLab` for tracked work, `repo-docs` for documentation policy (keep plans and roadmaps in GitHub issues), `gh-cli` for GitHub APIs, and `remote-machines` for remote GPU hosts.
- **Core references**: [docs/environment_registration.md](docs/environment_registration.md), [docs/policy.md](docs/policy.md), [policies/ai_native/DESIGN.md](policies/ai_native/DESIGN.md), [docs/frames.md](docs/frames.md), and [docs/data.md](docs/data.md).

## Isaac Sim 5.0 on remote GPUs

- Hydrate and verify Git LFS assets before starting Kit. Use `uv sync --locked --python 3.11 --extra isaac50 --extra test` in an isolated environment. Keep its cache and temporary files on the same volume as the environment. If a large NVIDIA wheel repeatedly fails to download, resume by byte range and check its `uv.lock` SHA-256 before installing it. See the [verified setup and recovery steps](https://github.com/AtticusZeller/RoboLab/issues/6).
- If bundled Warp reports CUDA error 36 or cannot resolve `cuDeviceGetUuid` on an R580 driver, load Warp 1.8.1 from a separate target through `PYTHONPATH` for diagnostics. Verify both its import path and CUDA initialization. Leave the locked environment unchanged.
- For camera diagnostics, use a separate Kit portable root and register the task by file path with `task_dirs=None`. If default MDL shaders fail, use `UsdPreviewSurface` overrides in the USD session layer only. Treat that run as a geometry and camera-path smoke test, not a color or texture benchmark. Track original-material rendering in [the MDL compiler follow-up](https://github.com/AtticusZeller/RoboLab/issues/7).

## Enforcement

| Rule | Enforced by |
|---|---|
| Import order (`I`) and first-party/IsaacLab grouping | `uv run ruff check .` (`pyproject.toml`) |
| `robolab.eval` robot-decoupling boundary (no `robolab.robots` / `robolab.registrations` outside `adapters/`) | `uvx tach check` (`tach.toml`) and `ruff check robolab/eval/` (`robolab/eval/ruff.toml` `TID251`) |
| Mutually exclusive Isaac stacks (`isaac50`/`isaac51`/`isaac60`) | `[tool.uv].conflicts` in `pyproject.toml` |
| Task schemas, frame contracts, GT state, recorder/exporter, sim smoke | `uv run pytest tests/` and `scripts/preflight_tasks.py` |
| Randomized initial-pose safety on new or edited scenes/tasks | `examples/check_init_pose.py` + `robolab-init-pose-check` |
| Binary, USD, HDF5, and media asset storage | Git LFS (`.gitattributes`) |
| SPDX headers, DCO sign-off, and no-hack core policy | [CONTRIBUTING.md](CONTRIBUTING.md) + `robolab-github-pr` |
| No privileged GT state in evaluated policy inputs | Code review (`verify-pr`) + `policies/ai_native` contracts |
