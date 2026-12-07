# Go2 Push/Glide Policy

Training and simulation playback instructions for `go2osc_push_glide_deploy`.
The policy and its friction/body-velocity estimator are trained together.

## Installation

```sh
git clone --branch ti237CU/warp-cuda-graph --single-branch https://github.com/Echo-Lee/MAE5110-LeggedRobot-Project.git
cd MAE5110-LeggedRobot-Project
uv sync --frozen
```

Run the following commands from the repository root.

## Training

On a machine with an NVIDIA GPU:

```sh
uv run --frozen --extra gpu python scripts/train.py \
    --task go2osc_push_glide_deploy --backend mujoco --device cuda:0 \
    --num_envs 4096 --max_iterations 3000 --save_interval 100 --seed 0 \
    --headless --disable_wandb
```

This uses 50 Hz control, 500 Hz physics, and 16 rollout steps per environment.

Outputs are saved in `logs/go2osc_push_glide_deploy/<run>/`:

- `model_<iteration>.pt`: actor, critic, estimator, and optimizer states.
- `files/`: automatically saved training source/configuration snapshot.

## Testing in simulation

Replace `RUN_DIRECTORY` with the run folder name and `3000` with the checkpoint
iteration to inspect. Keep the checkpoint inside its original run directory,
together with `files/`. `--original_cfg` loads that run's saved configuration.

### macOS

Use `mjpython` for the MuJoCo viewer:

```sh
uv run --frozen mjpython scripts/play.py \
    --task go2osc_push_glide_deploy --backend mujoco --device cpu --num_envs 1 \
    --load_run RUN_DIRECTORY --checkpoint 3000 --original_cfg \
    --friction 0.3 --basic-visuals --keyboard --friction 0.1
```

### Windows (PowerShell)

```powershell
uv run --frozen python scripts/play.py `
    --task go2osc_push_glide_deploy --backend mujoco --device cpu --num_envs 1 `
    --load_run RUN_DIRECTORY --checkpoint 3000 --original_cfg `
    --friction 0.3 --basic-visuals --keyboard --friction 0.1
```

`--friction 0.3` fixes the sliding friction coefficient; change it to test
other surfaces. I/K change forward velocity, J/L lateral velocity, N/M yaw,
and R resets the robot. For a fixed forward command, replace `--keyboard`
with `--command 1.0 0.0 0.0`.

Playback defaults to no EMA, matching training. Add `--ema_time_const 0.01`
for an optional smoothing experiment. Hardware deployment also defaults to no EMA.

## Hardware deployment

**One-time prerequisite:** complete the SDK installation and Ethernet
configuration in [Setup](README_DEPLOY.md#setup).

For Go2Osc, follow the **two steps below on your computer**, from the repository
root.

### 1. Export

```sh
uv run --frozen python -m go2_deploy.custom_implementation.export_go2osc \
    --run_name RUN_DIRECTORY --checkpoint 3000 --name osc_v1
```

Replace `RUN_DIRECTORY` with your training run folder. It must contain the
checkpoint and its saved `files/` configuration snapshot. This exports the
actor and estimator from the same checkpoint into `logs/policies/osc_v1/`.
Omit `--checkpoint` to select the highest-numbered checkpoint in that run.

### 2. Deploy

```sh
uv run --frozen python -m go2_deploy.custom_implementation.deploy_go2osc_remote \
    --bundle logs/policies/osc_v1 --host unitree@192.168.123.18
```

Replace the robot address as needed. This command transfers the repository
and bundle, then starts the Go2Osc deployment program on the robot automatically.
Both models are loaded and the estimator is attached before the controller
starts. Control runs at **50 Hz**, with **KP 20, KD 0.5 and EMA disabled**.
Use the normal remote-controller procedure to activate the policy.

**Optional wireless startup:** add `--install` to step 2 to install the remote
startup service instead of starting immediately. Then hold L1 + R1 for 1 s
to start, and L2 + R2 for 1 s to stop.
