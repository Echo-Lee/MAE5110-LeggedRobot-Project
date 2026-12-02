"""Custom callbacks need only the model supplied by the deployment owner."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

REPOSITORY = Path(__file__).resolve().parents[2]
BLOCK_SIMULATORS = """\
import importlib.abc
import sys

blocked = {
    "gym", "gymnasium", "mujoco", "mujoco_warp", "warp", "vlearn", "learning",
    "isaacgym", "unitree_sdk2py", "cyclonedds",
}
attempted = []

class NoSimulatorImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise ModuleNotFoundError(
                "simulator/SDK deliberately unavailable", name=fullname
            )

sys.meta_path.insert(0, NoSimulatorImports())
"""
CHECK_IMPORTS = """\
assert not attempted, attempted
assert not any(name.split(".")[0] in blocked for name in sys.modules)
"""


def _without_simulators(code, *arguments):
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY))
    return subprocess.run(
        [
            sys.executable,
            "-c",
            BLOCK_SIMULATORS + textwrap.dedent(code) + CHECK_IMPORTS,
            *arguments,
        ],
        cwd=REPOSITORY,
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )


def test_task_import_and_discovery_need_neither_simulator_nor_bundle():
    result = _without_simulators(
        """
        from go2_deploy.custom_implementation.go2osc_push_glide_deploy import (
            ACTOR_OBSERVATIONS, Go2OscPushGlide,
        )
        from go2_deploy.custom_implementation.custom_config import CustomConfig
        from go2_deploy.deploy_config import DeployConfig
        from go2_deploy.utility.import_custom_impl import load_custom_impl

        implementation = load_custom_impl("go2osc_push_glide_deploy")
        assert isinstance(implementation, CustomConfig)
        assert implementation.obs_vector == ACTOR_OBSERVATIONS
        assert DeployConfig(implementation).obs_dim() == 58
        assert Go2OscPushGlide.task_name == implementation.task_name
        """
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_callbacks_run_without_model_loading_or_training_imports():
    result = _without_simulators(
        """
        import copy
        import math
        from types import SimpleNamespace
        import torch
        from go2_deploy.custom_implementation.go2osc_push_glide_deploy import (
            DEPLOY_SETTINGS, ONBOARD_OBSERVATIONS, Go2OscPushGlide,
        )
        from go2_deploy.deploy_config import DeployConfig

        def forbidden_load(*args, **kwargs):
            raise AssertionError("CustomConfig must not load a model file")
        torch.load = forbidden_load
        torch.jit.load = forbidden_load

        class SuppliedEstimator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = copy.deepcopy(DEPLOY_SETTINGS["estimator"])
                self.register_buffer("target_scale", torch.tensor([1., .4, .4, .4]))
            def forward(self, window):
                return torch.tensor([[.3, 0., 0., 0.]]).expand(window.shape[0], -1)

        implementation = Go2OscPushGlide()
        implementation.set_estimator(SuppliedEstimator())
        cfg = DeployConfig(implementation)
        message = SimpleNamespace(
            motor_state=[SimpleNamespace(q=q, dq=0., tau_est=0.)
                         for q in [0., .66, -1.36] * 4],
            imu_state=SimpleNamespace(quaternion=[1., 0., 0., 0.],
                gyroscope=[0., 0., 0.], accelerometer=[0., 0., 9.81]),
        )
        remote = SimpleNamespace(lin_vel_x=1., lin_vel_y=0., yaw_vel=0.)
        controller = SimpleNamespace(
            cfg=cfg, rl_controller=SimpleNamespace(policy=torch.nn.Linear(58, 12)),
            remote_controller=remote, last_lowstate_msg=message,
            last_action=torch.zeros(2, 12), _state=SimpleNamespace(name="CUSTOM_CTRL"),
        )
        for name, value in implementation.get_custom_buffers_dict().items():
            setattr(controller, name, value)
        pieces = implementation.get_custom_obs_pieces()
        for step in range(100):
            remote.lin_vel_x = 1.0 if step < 50 else 0.0
            implementation.update_custom_buffers(controller, step / cfg.ctrl_freq)
            for name, size in ONBOARD_OBSERVATIONS.items():
                value = pieces[name](controller, message)
                assert value.shape == (size,) and torch.isfinite(value).all()
        layout = DEPLOY_SETTINGS["estimator"]
        length = layout["frames"] * layout["stride"]
        assert controller.go2osc_onboard.history.shape[1] == length
        assert cfg.ema_time_const == .01
        alpha = 1 - math.exp(-1 / (cfg.ctrl_freq * .01))
        assert abs(cfg.ema_smoothing_factor - alpha) < 1e-7
        assert (cfg.kp, cfg.kd) == (20., .5)
        print("CALLBACKS_OK: supplied estimator, 100 steps, no model loading")
        """
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CALLBACKS_OK" in result.stdout
