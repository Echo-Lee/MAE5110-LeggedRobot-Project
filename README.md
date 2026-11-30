# Go2 Push/Glide Policy

Training and simulation playback instructions for `go2osc_push_glide_deploy`.
The policy and its friction/body-velocity estimator are trained together.

## Installation

```sh
git clone --branch dev-chenyuli --single-branch https://github.com/Echo-Lee/MAE5110-LeggedRobot-Project.git
cd MAE5110-LeggedRobot-Project
uv sync --frozen
```

Run the following commands from the repository root.

## Training

On a machine with an NVIDIA GPU:

```sh
uv run --frozen --extra gpu python scripts/train.py \
    --task go2osc_push_glide_deploy --backend mujoco --device cuda:0 \
    --num_envs 4096 --max_iterations 4000 --save_interval 50 --seed 0 \
    --headless --disable_wandb
```

This uses 100 Hz control, 500 Hz physics, and 16 rollout steps per environment.
Training starts from scratch; no pretrained actor or estimator is required.
Action EMA is disabled during training.

Outputs are saved in `logs/go2osc_push_glide_deploy/<run>/`:

- `model_<iteration>.pt`: actor, critic, estimator, and optimizer states.
- `files/`: automatically saved training source/configuration snapshot.

## Testing in simulation

Replace `RUN_DIRECTORY` with the run folder name and `4000` with the checkpoint
iteration to inspect. Keep the checkpoint inside its original run directory,
together with `files/`. `--original_cfg` loads that run's saved configuration.

### macOS

Use `mjpython` for the MuJoCo viewer:

```sh
uv run --frozen mjpython scripts/play.py \
    --task go2osc_push_glide_deploy --backend mujoco --device cpu --num_envs 1 \
    --load_run RUN_DIRECTORY --checkpoint 4000 --original_cfg \
    --friction 0.3 --basic-visuals --keyboard
```

### Windows (PowerShell)

```powershell
uv run --frozen python scripts/play.py `
    --task go2osc_push_glide_deploy --backend mujoco --device cpu --num_envs 1 `
    --load_run RUN_DIRECTORY --checkpoint 4000 --original_cfg `
    --friction 0.3 --basic-visuals --keyboard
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
Submit this file and the training run directory, including the selected
checkpoint and its `files/` snapshot. Model loading is handled by the staff
deployment program; the custom file does not read model files or export bundles.

**Two networks are required at inference: the actor and the estimator.** Both
are stored in the same training checkpoint; no separate estimator file is
needed. The estimator predicts friction and body-frame linear velocity from
proprioceptive history. The oscillator is a stateful calculation, not another
learned model. No additional external sensor is required.

### Load and connect the estimator (staff deployment program)

After selecting the actor's checkpoint and constructing `deploy_cfg`, load
the estimator from that same checkpoint:

```python
import torch
from learning.modules.history_estimator import HistoryStateEstimator

checkpoint = torch.load(
    "logs/go2osc_push_glide_deploy/RUN_DIRECTORY/model_4000.pt",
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

Loading the complete estimator state restores its input normalization and
target scaling as well as its network weights. Use iteration 2000 or later,
after the training handover to estimated observations is complete.

`set_estimator()` is already implemented in our custom file. It is an extra
Osc integration hook: **the stock actor-only loader does not call it**.
This connection in the staff loader is the remaining hardware integration step.
The loading example above belongs in the staff program, not in CustomConfig.

Once connected, the custom callbacks maintain the history buffer, run the
estimator, update the oscillators, and construct the 58-input actor observation.
They also apply joint-target bounds and configure KP 20, KD 0.5, and action
EMA with a **0.01 s** time constant through the public control loop. The current
upstream deployment uses CPU inference. Training remains unchanged.
