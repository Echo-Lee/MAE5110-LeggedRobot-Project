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

Replace `RUN_DIRECTORY` with the run folder name and `2000` with the checkpoint
iteration to inspect. Keep the checkpoint inside its original run directory,
together with `files/`. `--original_cfg` loads that run's saved configuration.

### macOS

Use `mjpython` for the MuJoCo viewer:

```sh
uv run --frozen mjpython scripts/play.py \
    --task go2osc_push_glide_deploy --backend mujoco --device cpu --num_envs 1 \
    --load_run RUN_DIRECTORY --checkpoint 2500 --original_cfg \
    --friction 0.3 --basic-visuals --keyboard --friction 0.1
```

### Windows (PowerShell)

```powershell
uv run --frozen python scripts/play.py `
    --task go2osc_push_glide_deploy --backend mujoco --device cpu --num_envs 1 `
    --load_run RUN_DIRECTORY --checkpoint 2000 --original_cfg `
    --friction 0.3 --basic-visuals --keyboard --friction 0.1
```

`--friction 0.3` fixes the sliding friction coefficient; change it to test
other surfaces. I/K change forward velocity, J/L lateral velocity, N/M yaw,
and R resets the robot. For a fixed forward command, replace `--keyboard`
with `--command 1.0 0.0 0.0`.

Playback defaults to no EMA, matching training. Add `--ema_time_const 0.01`
to preview the intended deployment smoothing.

## WIP: hardware CustomConfig

Custom implementation:
[`go2_deploy/custom_implementation/go2osc_push_glide_deploy.py`](go2_deploy/custom_implementation/go2osc_push_glide_deploy.py).

**An estimator is used for inference:** it estimates the ground friction
coefficient and body-frame linear velocity, which are included in the actor
policy's observation vector.

### Networks used during deployment

Both the actor and estimator run at 50 Hz.

- **Actor:** converts 58 current observations (IMU and joint state, commands,
  previous joint targets, oscillator/controller state, and estimated friction
  and velocity) into 12 joint-target actions, one per actuated joint.
- **Estimator:** reads 2500 inputs: 25 history frames × 100 features, covering
  IMU, joint state and torques, commands, previous targets, oscillator phases,
  and kinematics-based foot features. It outputs 4 estimates: the ground
  friction coefficient and body-frame linear velocity (`mu_hat, vx_hat,
  vy_hat, vz_hat`), which feed the actor's observation vector.

### Load and connect the estimator (staff deployment program)

After selecting the actor's checkpoint, load the estimator from that same
checkpoint:

```python
import torch
from learning.modules.history_estimator import HistoryStateEstimator

checkpoint = torch.load(
    "logs/go2osc_push_glide_deploy/RUN_DIRECTORY/model_2000.pt",
    map_location="cpu",
    weights_only=True,
)
env_state = checkpoint["env_state_dict"]
estimator_config = env_state["estimator_config"]
estimator = HistoryStateEstimator(
    features=estimator_config["features"],
    feature_dims=estimator_config["feature_dims"],
    frames=estimator_config["frames"],
    stride=estimator_config["stride"],
    hidden_dims=estimator_config["hidden_dims"],
    activation=estimator_config["activation"],
)
estimator.load_state_dict(env_state["state_estimator"]["model"])
estimator.eval()

# Before constructing MainController:
deploy_cfg.custom_impl.set_estimator(estimator)
```

`set_estimator()` is already implemented in our custom file.
