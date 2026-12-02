# Workflow: how the code fits together

An overview of the training stack for the Go2 push-glide policy and the learned state estimator. Paths are from the repository root.

## 1. The big picture

```
scripts/train.py ──► task_registry ──► Env (simulation + rewards + observations)
                                   └─► Runner (PPO loop) ──► Actor / Critic networks
                                                         └─► checkpoints in logs/
scripts/play.py, scripts/record_go2osc_stop.py ──► load a checkpoint and run it
```

A **task** is a name (e.g. `go2osc_push_glide`) bound to three classes: an **environment class**, an **environment config** and a **runner config**. Everything is selected by that name.

## 2. Environments (`gym/envs/`)

Each class inherits from the one above it and adds only its own features:

| Class | File | Adds |
|---|---|---|
| `TaskSkeleton` → `BaseTask` | `gym/envs/base/` | `step()`/`reset()` structure, `get_states()` (reads named observations, divided by their scale) |
| `LeggedRobot` | `base/legged_robot.py` | Physics loop: `decimation` physics steps per control step, terminations, domain randomization |
| `Go2` | `go2/go2.py` | Go2 robot, PD joint control, standard rewards |
| `Go2Osc` → `Go2OscDirectional` | `go2/go2osc.py` | Decentralized phase oscillators per leg (gait clocks) |
| `Go2OscPushGlide` | `go2/go2osc.py` | **Team policy's env:** push/glide gait, `foot_traction_obs`, `contact_friction_obs` |
| `Go2OscPushGlideEst` | `go2/go2osc_est.py` | **State estimator:** accelerometer, mid-episode friction switches, in-env estimator publishing μ̂ and v̂ |

**Step order per control step (100 Hz):** `_pre_decimation_step` → 5 × (`compute torques` → physics → `_post_physics_step`) → `_post_decimation_step` → terminations and resets (`_reset_idx`). Subclasses override these hooks and call `super()` first.

**Physics backends** (`gym/envs/base/*_backend.py`): MuJoCo CPU (default, playback), MuJoCo Warp (GPU training), VSim (optional). Same task code on all.

**Domain randomization** (`base/domain_randomization.py`): friction per environment, at startup (`startup.contact_friction_range`, optional `contact_friction_bins`) and optionally per episode (`episode.resample_contact_friction`).

## 3. Configs (`*_config.py`)

Each task has a pair of nested config classes, inherited the same way as the environments:

| Config | Controls | Examples |
|---|---|---|
| `...Cfg` (environment) | Simulation, commands, friction, oscillators, reward settings, observation `scaling` | `Go2OscPushGlideCfg`, `Go2OscPushGlideEstCfg` |
| `...RunnerCfg` (learning) | Actor/critic inputs (`actor.obs`, `critic.obs`), network sizes, reward **weights**, PPO settings, experiment name | `Go2OscPushGlideRunnerCfg` |

Observations are named attributes of the environment. Listing a name in `actor.obs` feeds that tensor to the actor. Each training run saves its full config as `effective_config.json` next to its checkpoints.

## 4. Registering a task (`gym/envs/__init__.py`)

Add the class, config and runner config to `class_dict`, `config_dict` and `runner_config_dict`, then map the task name in `task_dict`. Example: `"go2osc_push_glide_est": ["Go2OscPushGlideEst", "Go2OscPushGlideEstCfg", "Go2OscPushGlideEstRunnerCfg"]`.

## 5. Learning (`learning/`)

| Component | File | Role |
|---|---|---|
| `OnPolicyRunner` | `runners/on_policy_runner.py` | Rollout → PPO update loop, saving and loading checkpoints. Calls optional env hooks: `set_learning`, `checkpoint_state`, `load_checkpoint_state`. |
| `OscillatorRunner` | `runners/oscillator_runner.py` | `OnPolicyRunner` plus the oscillator tasks' observation noise |
| `PPO2` | `algorithms/ppo2.py` | PPO with separate actor and critic optimizers |
| `Actor` / `Critic` | `modules/actor.py`, `critic.py` | MLPs with input normalization. **The actor is the policy**: inputs → 12 joint targets. The critic scores states; training only. |
| `HistoryStateEstimator` | `modules/history_estimator.py` | MLP over a 0.5 s sensor history → μ̂, v̂ₓ, v̂_y, v̂_z |
| `ConcurrentEstimator` | same file | Runs the estimator inside the env each step and trains it on true labels while `set_learning(True)` |

**What runs where:** in training, the critic and the estimator's labels use privileged simulator values (true μ, true velocity, contact forces). On the robot, only the actor and the estimator run, from onboard sensors.

## 6. Policies and checkpoints

| What | Where |
|---|---|
| Training output | `logs/<experiment_name>/<date>_<run_name>/model_<iter>.pt` (+ `effective_config.json`) |
| Checkpoint contents | Actor, critic, optimizers, iteration; for the `_est` task also the estimator (`env_state_dict`) |
| A shareable policy folder | `model_500.pt` + `policy.json` (checkpoint, SHA-256, source commit, actor/critic inputs) + `effective_config.json` |
| Current base policy | `logs/go2osc_main1500/go2osc_push_glide/` (`main`'s code, 1500 iterations). Stages 1–4 used `logs/go2osc_retrain_508282d/go2osc_push_glide/`. |

`logs/` is git-ignored; policies are shared by uploading the folder, not by committing it.

## 7. Scripts (`scripts/`)

| Script | Use |
|---|---|
| `train.py` | `uv run scripts/train.py --task go2osc_push_glide --backend mujoco --device cuda:0 --num_envs 4096 --max_iterations 500 --headless`. `--resume --load_run <run>` continues from a checkpoint. |
| `play.py` | Interactive playback in the MuJoCo viewer (keyboard commands): `--task ... --load_run ... --device cpu` |
| `record_go2osc_stop.py` | Team's reproducible test: run at a commanded speed, then command a stop; writes `.mp4`, `.npz` trace and `.json` metrics. `--policy-dir`, `--friction`, `--speed`, `--no-video`. |

## 8. Tests

| Location | Covers | Run |
|---|---|---|
| `tests/unit_tests/` | Backends, tasks, rewards, observations, registry, runners, estimator, `go2osc_est` | `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest tests/unit_tests` |
| `gym/**/test_*.py`, `learning/**/test_*.py` | Math, normalization, logger, domain randomization | `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest gym learning` |

- **Markers:** tests needing GPU Warp, VSim or the Unitree SDK are skipped by default (`-m "not warp and not vsim and not unitree"`).
- `test_task_registry.py` builds **every** registered task and runs one step, so a new task is tested automatically.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is only needed when a ROS installation puts its pytest plugins on the path.
- Lint and format: `uv run ruff check gym learning tests scripts` and `uv run ruff format`.

## 9. Adding a feature: the usual path

1. **Subclass** the environment and its configs; override hooks and call `super()`. Don't edit the team's classes.
2. **Register** the task name.
3. **Unit test** the new behaviour (build a small CPU env as in `tests/unit_tests/test_go2osc_est.py`).
4. **Train** on a feature branch; commit first so the run maps to a commit.
5. **Evaluate** with the same scripts and seeds as the baseline; compare in tables and plots.
6. **Open a PR** into `main` with the results.
