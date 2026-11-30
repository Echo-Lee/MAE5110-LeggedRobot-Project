"""Opt-in playback filtering preserves physical targets and reset boundaries."""

import math

import pytest
import torch

from gym.envs.go2.go2osc_est import Go2OscPushGlideEst
from scripts.play import get_play_args
from tests.unit_tests.test_go2osc_onboard import _make

TASK = "go2osc_push_glide_deploy"


@pytest.mark.parametrize("value", ["0", "-0.1", "nan", "inf"])
def test_invalid_playback_ema_is_rejected(value):
    with pytest.raises(SystemExit) as error:
        get_play_args(["--task", TASK, f"--ema_time_const={value}"])
    assert error.value.code == 2


def test_playback_ema_is_opt_in():
    assert get_play_args(["--task", TASK]).ema_time_const is None
    args = get_play_args(["--task", TASK, "--ema_time_const", "0.095"])
    assert args.ema_time_const == 0.095


@pytest.mark.parametrize("physics_frequency", [100, 500])
def test_ema_filters_after_limits_once_per_control_step(physics_frequency):
    def configure(cfg):
        cfg.control.desired_sim_frequency = physics_frequency

    env, _, backend = _make(configure)
    try:
        assert not hasattr(env, "_playback_ema_target")
        previous = env.dof_pos_target.clone()
        env.configure_playback_ema(0.095)
        # Obtain the actual clamp without EMA, including the joint margins.
        env.dof_pos_target.fill_(100.0)
        Go2OscPushGlideEst._limit_joint_targets(env)
        clamped = env.dof_pos_target.clone()
        assert not torch.all(clamped == 100.0)
        alpha = -math.expm1(-env.dt / 0.095)
        with torch.no_grad():
            for _ in range(2):
                env.dof_pos_target.fill_(100.0)
                env.step()
                previous = alpha * clamped + (1 - alpha) * previous
                torch.testing.assert_close(env.dof_pos_target, previous)
                torch.testing.assert_close(env._playback_ema_target, previous)
                # The policy observes the filtered target from the previous step.
                torch.testing.assert_close(
                    env.get_states(["dof_pos_target"]),
                    previous / env.scales["dof_pos_target"],
                )
    finally:
        backend.close()


def test_ema_reset_preserves_other_robots_and_learning_disables_filter():
    env, _, backend = _make()
    try:
        env.configure_playback_ema(0.095)
        env.dof_pos_target.fill_(0.1)
        env._limit_joint_targets()
        before = env._playback_ema_target.clone()
        env._reset_idx(torch.tensor([True, False, False, False]))
        torch.testing.assert_close(env._playback_ema_target[0], env.dof_pos_target[0])
        torch.testing.assert_close(env._playback_ema_target[1:], before[1:])
        env.set_learning(True)
        assert not hasattr(env, "_playback_ema_target")
        env.dof_pos_target.fill_(0.1)
        env._limit_joint_targets()
        torch.testing.assert_close(env.dof_pos_target, torch.full((4, 12), 0.1))
    finally:
        backend.close()
