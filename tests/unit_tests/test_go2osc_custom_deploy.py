"""Standalone observations match training; loading belongs to deployment staff."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from go2_deploy.custom_implementation.go2osc_push_glide_deploy import (
    DEPLOY_SETTINGS,
    ONBOARD_OBSERVATIONS,
    STANDING_PHASE,
    ClampedPolicy,
    Go2OscOnboard,
    Go2OscPushGlide,
    leg_kinematics,
    read_command,
)
from go2_deploy.deploy_config import DeployConfig
from go2_deploy.utility import deploy_utility
from go2_deploy.rl_controller import RLController
from tests.unit_tests.test_go2osc_onboard import _make, NUM_ENVS

QGYM_TO_UNITREE = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]


@pytest.fixture
def env():
    task, _, backend = _make(
        lambda cfg: setattr(cfg.sensing, "foot_force_time_constant", 0.02)
    )
    try:
        yield task
    finally:
        backend.close()


def _sensors(env):
    actuated = env.actuated_dof_indices
    return {
        "dof_pos": env.dof_pos.index_select(1, actuated).clone(),
        "dof_vel": env.dof_vel.index_select(1, actuated).clone(),
        "torques": env.torques.clone(),
        "base_ang_vel": env.base_ang_vel.clone(),
        "projected_gravity": env.projected_gravity.clone(),
        "base_lin_acc": env.base_lin_acc.clone(),
        "dof_pos_target": env.dof_pos_target.clone(),
    }


def _onboard(env):
    model = env.estimator.model
    return Go2OscOnboard(
        copy.deepcopy(DEPLOY_SETTINGS),
        lambda window: model(window) * model.target_scale,
        num_robots=env.num_envs,
    )


def _phase_error(a, b):
    return torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs().max().item()


def _command_schedule(step):
    """Commands [N, 3] over a run: walk, turn, sidestep, then a carved stop."""
    table = torch.tensor(
        [
            [1.5, 0.0, 0.0],
            [0.8, 0.0, 0.4],
            [0.0, 0.3, 0.0],
            [-0.8, 0.0, 0.0],
        ]
    )
    if step >= 80:
        table = torch.tensor(
            [
                [0.0, 0.0, 0.5],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -0.5],
            ]
        )
    return table


def _drive(env, steps, after_step):
    """Step the environment with moving joint targets and scheduled commands.

    Commands change where the simulator changes them: inside the step,
    before the speed target advances. ``after_step(step, command)`` runs
    once the step is complete. Stops at the first fall.
    """
    schedule = {"command": _command_schedule(0)}
    count_down = env._count_down_sliding_stops

    def change_command():
        count_down()
        env.commands[:] = schedule["command"]

    env._count_down_sliding_stops = change_command
    compared = 0
    for step in range(steps):
        schedule["command"] = _command_schedule(step + 1)
        wave = 0.25 * math.sin(0.3 * step)
        pattern = torch.tensor([0.0, 1.0, -1.5] * 4) * wave
        pattern = pattern * torch.tensor([1.0, -1.0, -1.0, 1.0]).repeat_interleave(3)
        env.dof_pos_target[:] = pattern
        env.step()
        if (env.terminated | env.timed_out).any():
            break
        after_step(step, schedule["command"])
        compared += 1
    return compared


def test_leg_kinematics_match_the_simulated_bodies(env):
    geometry = DEPLOY_SETTINGS["leg_geometry"]
    for _ in range(3):
        env.dof_pos_target[:] = 0.6 * (torch.rand(NUM_ENVS, 12) - 0.5)
        for _ in range(15):
            env.step()
        env._refresh_leg_kinematics()
        jacobian, lever = leg_kinematics(
            env.dof_pos.index_select(1, env.actuated_dof_indices), geometry
        )
        torch.testing.assert_close(lever, env._leg_lever, atol=2e-5, rtol=0)
        torch.testing.assert_close(jacobian, env._leg_jacobian, atol=2e-5, rtol=0)


def test_onboard_reset_matches_an_environment_reset(env):
    everyone = torch.ones(NUM_ENVS, dtype=torch.bool)
    env.commands[:] = _command_schedule(0)
    env._reset_idx(everyone)
    onboard = _onboard(env)
    observations = onboard.reset(
        _sensors(env),
        env.commands,
        phase=env.oscillators,
        clock_speed=env.clock_speed_obs,
    )
    for name in ONBOARD_OBSERVATIONS:
        torch.testing.assert_close(
            observations[name], getattr(env, name), atol=1e-5, rtol=0
        )
    torch.testing.assert_close(onboard.push, env._push_signal, atol=1e-5, rtol=0)


def test_onboard_follows_the_environment_step_by_step(env):
    everyone = torch.ones(NUM_ENVS, dtype=torch.bool)
    env.commands[:] = _command_schedule(0)
    env._reset_idx(everyone)
    # Begin on the moving clocks, whatever friction the untrained estimator
    # reports: an episode that starts already at speed.
    env.clock_speed_obs.fill_(0.6)
    env._refresh_onboard_push_signal(everyone)
    onboard = _onboard(env)
    onboard.reset(
        _sensors(env),
        env.commands,
        phase=env.oscillators,
        clock_speed=env.clock_speed_obs,
    )
    worst = {"phase": 0.0, "speed": 0.0, "friction": 0.0, "velocity": 0.0, "push": 0.0}
    worst["command"] = 0.0
    fastest = {"speed": 0.0}

    def compare(step, command):
        observations = onboard.step(_sensors(env), command)

        def gap(a, b):
            return (a - b).abs().max().item()

        worst["phase"] = max(
            worst["phase"], _phase_error(onboard.phase, env.oscillators)
        )
        worst["speed"] = max(
            worst["speed"], gap(observations["clock_speed_obs"], env.clock_speed_obs)
        )
        worst["friction"] = max(
            worst["friction"],
            gap(observations["contact_friction_hat"], env.contact_friction_hat),
        )
        worst["velocity"] = max(
            worst["velocity"],
            gap(observations["base_lin_vel_hat"], env.base_lin_vel_hat),
        )
        worst["push"] = max(worst["push"], gap(onboard.push, env._push_signal))
        worst["command"] = max(
            worst["command"],
            gap(observations["governed_commands"], env.governed_commands),
        )
        fastest["speed"] = max(fastest["speed"], env.clock_speed_obs.abs().max().item())

    compared = _drive(env, 160, compare)
    # At least 1.2 s of the run compared before a fall, at any control rate.
    assert compared * env.dt >= 1.2, f"only {compared} steps before a fall"
    assert worst["command"] < 1e-3, worst
    assert worst["phase"] < 1e-3, worst
    assert worst["speed"] < 1e-4, worst
    assert worst["friction"] < 1e-3, worst
    assert worst["velocity"] < 1e-3, worst
    assert worst["push"] < 1e-3, worst
    # The run exercised the moving clocks and a speed target that moved.
    assert fastest["speed"] > 0.1


def _lowstate(env, row):
    """What the Go2 would report in the environment's present state."""
    actuated = env.actuated_dof_indices
    q = env.dof_pos.index_select(1, actuated)[row][QGYM_TO_UNITREE]
    dq = env.dof_vel.index_select(1, actuated)[row][QGYM_TO_UNITREE]
    tau = env.torques[row][QGYM_TO_UNITREE]
    x, y, z, w = env.base_quat[row].tolist()
    return SimpleNamespace(
        motor_state=[
            SimpleNamespace(q=q[i].item(), dq=dq[i].item(), tau_est=tau[i].item())
            for i in range(12)
        ],
        imu_state=SimpleNamespace(
            quaternion=[w, x, y, z],
            gyroscope=env.base_ang_vel[row].tolist(),
            accelerometer=env.base_lin_acc[row].tolist(),
        ),
    )


def test_deploy_file_reproduces_the_training_observation(env, capsys):
    from gym.utils.task_registry import task_registry

    _, runner_cfg = task_registry.get_cfgs("go2osc_push_glide_deploy")
    runner_cfg.runner.device = "cpu"
    runner_cfg.logging.enable_local_saving = False
    runner_cfg.log_dir = None
    runner = task_registry.make_alg_runner(env, runner_cfg)
    runner.switch_to_eval()
    implementation = Go2OscPushGlide()
    implementation.set_estimator(copy.deepcopy(env.estimator.model))
    cfg = DeployConfig(implementation)
    row = 0
    everyone = torch.ones(NUM_ENVS, dtype=torch.bool)
    env.commands[:] = _command_schedule(0)
    env._reset_idx(everyone)
    # A reset draws a random command; use the scheduled one on both sides.
    env.commands[:] = _command_schedule(0)
    # The robot starts on standing clocks; give the simulator the same.
    env.oscillators[:] = STANDING_PHASE
    env._refresh_oscillator_observations()
    env.estimator.reset(everyone, env._estimator_inputs())
    env._publish_estimate()
    env._advance_clock_speed(everyone)
    # The robot's controller starts at rest: v_t = 0.
    env.clock_speed_obs.zero_()
    env._refresh_onboard_push_signal(everyone)

    remote = SimpleNamespace(lin_vel_x=0.0, lin_vel_y=0.0, yaw_vel=0.0)
    controller = SimpleNamespace(
        cfg=cfg,
        rl_controller=RLController(cfg, policy=copy.deepcopy(runner.alg.actor)),
        obs_vec_size=cfg.obs_dim(),
        remote_controller=remote,
        last_action=torch.zeros(2, 12),
        last_command=torch.zeros(3),
        last_lowstate_msg=None,
        _state=SimpleNamespace(name="RECOVERY"),
    )
    for key, value in implementation.get_custom_buffers_dict().items():
        setattr(controller, key, value)

    def tick(command):
        remote.lin_vel_x, remote.lin_vel_y, remote.yaw_vel = command[row].tolist()
        controller.last_lowstate_msg = _lowstate(env, row)
        controller.last_action[0] = env.dof_pos_target[row]
        implementation.update_custom_buffers(controller, 0.0)
        return deploy_utility.lowstate_to_obs(controller, controller.last_lowstate_msg)

    # Before the policy takes over the implementation only restarts itself.
    observation = tick(env.commands)
    controller._state = SimpleNamespace(name="CUSTOM_CTRL")
    # At takeover it reports the on-board signals for a check by eye.
    implementation.update_custom_buffers(controller, 10.0)
    report = capsys.readouterr().out
    assert "go2osc check | foot load" in report and "accelerometer" in report
    controller.go2osc_running = False
    observation = tick(env.commands)
    expected = runner.get_obs(runner.actor_cfg["obs"])[row]
    torch.testing.assert_close(observation, expected, atol=2e-4, rtol=0)
    worst = {"observation": 0.0, "action": 0.0}

    def compare(step, command):
        observation = tick(command)
        expected = runner.get_obs(runner.actor_cfg["obs"])[row]
        worst["observation"] = max(
            worst["observation"], (observation - expected).abs().max().item()
        )
        with torch.no_grad():
            action = controller.rl_controller.policy(observation)
            reference = runner.alg.actor.act_inference(expected.unsqueeze(0))[0]
        low, high = (
            torch.tensor(bound)
            / torch.tensor(controller.go2osc_settings["action_scale"])
            for bound in controller.go2osc_settings["target_offset_bounds"]
        )
        reference = torch.maximum(torch.minimum(reference, high), low)
        worst["action"] = max(worst["action"], (action - reference).abs().max().item())

    compared = _drive(env, 160, compare)
    # At least 1.2 s of the run compared before a fall, at any control rate.
    assert compared * env.dt >= 1.2, f"only {compared} steps before a fall"
    assert worst["observation"] < 2e-3, worst
    assert worst["action"] < 2e-2, worst


def test_estimator_must_be_provided_by_the_deployment_owner():
    implementation = Go2OscPushGlide()
    with pytest.raises(RuntimeError, match="set_estimator"):
        implementation.get_custom_buffers_dict()


def test_estimator_normalization_and_physical_units_are_preserved(env):
    model = copy.deepcopy(env.estimator.model)
    with torch.no_grad():
        model.input_mean.fill_(0.3)
        model.input_std.fill_(0.7)
    implementation = Go2OscPushGlide()
    implementation.set_estimator(model)
    onboard = implementation.get_custom_buffers_dict()["go2osc_onboard"]
    size = sum(model.config["feature_dims"]) * model.config["frames"]
    window = torch.randn(1, size)
    with torch.no_grad():
        mu, velocity = model.predict(window)
        actual = onboard.estimator(window)
    torch.testing.assert_close(actual, torch.cat((mu[:, None], velocity), dim=1))
    assert not model.training


def test_estimator_with_different_history_cannot_be_bound(env):
    model = copy.deepcopy(env.estimator.model)
    model.config["frames"] += 1
    with pytest.raises(ValueError, match="frames"):
        Go2OscPushGlide().set_estimator(model)


def test_callback_sets_ema_once_and_clamps_before_filtering(env):
    implementation = Go2OscPushGlide()
    implementation.set_estimator(copy.deepcopy(env.estimator.model))
    cfg = DeployConfig(implementation)
    policy = torch.nn.Linear(58, 12)
    with torch.no_grad():
        policy.weight.zero_()
        policy.bias.fill_(1000.0)
    controller = SimpleNamespace(
        cfg=cfg,
        rl_controller=RLController(cfg, policy=policy),
        last_lowstate_msg=None,
    )
    for key, value in implementation.get_custom_buffers_dict().items():
        setattr(controller, key, value)
    implementation.update_custom_buffers(controller, 0.0)
    wrapped = controller.rl_controller.policy
    implementation.update_custom_buffers(controller, 0.01)
    assert controller.rl_controller.policy is wrapped
    assert isinstance(wrapped, ClampedPolicy)
    assert cfg.ema_time_const == 0.01
    assert cfg.ema_smoothing_factor == pytest.approx(
        1 - math.exp(-(1.0 / cfg.ctrl_freq) / cfg.ema_time_const)
    )
    assert (cfg.kp, cfg.kd) == (20.0, 0.5)
    torch.testing.assert_close(
        controller.rl_controller.act(torch.zeros(58)),
        torch.tensor(DEPLOY_SETTINGS["target_offset_bounds"][1]),
    )


def test_commands_respect_training_limits_and_stick_deadband():
    cfg = DeployConfig(Go2OscPushGlide())
    cfg.custom_impl.configure_runner(cfg)
    controller = SimpleNamespace(
        cfg=cfg,
        go2osc_settings=DEPLOY_SETTINGS,
        remote_controller=SimpleNamespace(lin_vel_x=-2.0, lin_vel_y=0.3, yaw_vel=-0.5),
    )
    torch.testing.assert_close(
        read_command(controller), torch.tensor([-1.0, 0.3, -0.5])
    )
    controller.remote_controller = SimpleNamespace(
        lin_vel_x=0.05, lin_vel_y=-0.01, yaw_vel=0.4
    )
    torch.testing.assert_close(read_command(controller), torch.tensor([0.0, 0.0, 0.4]))


def test_explicit_profile_matches_training(env):
    actuated = env.actuated_dof_indices
    expected = {
        "weight": env._backend.link_mass.sum(dim=1).mean() * 9.81,
        "default_dof_pos": env.default_dof_pos[0, actuated],
        "action_scale": env.scales["dof_pos_target"],
        "joint_limits": env.dof_pos_limits.index_select(0, actuated),
    }
    for key, value in expected.items():
        torch.testing.assert_close(
            torch.tensor(DEPLOY_SETTINGS[key]), value, rtol=0, atol=0
        )
    assert (
        DEPLOY_SETTINGS["load_time_constant"]
        == env.cfg.sensing.foot_force_time_constant
    )
    assert DEPLOY_SETTINGS["dt"] == pytest.approx(env.dt)
    assert DEPLOY_SETTINGS["substeps"] == env.cfg.control.decimation
    for key in ("features", "feature_dims", "frames", "stride"):
        assert DEPLOY_SETTINGS["estimator"][key] == env.estimator.model.config[key]
    for name, value in DEPLOY_SETTINGS["estimator"]["scales"].items():
        torch.testing.assert_close(
            torch.tensor(value),
            torch.as_tensor(env.scales[name]).flatten(),
            rtol=0,
            atol=0,
        )
    bounds = env._joint_target_bounds()
    limit = env.cfg.control.action_limit * env.scales["dof_pos_target"]
    torch.testing.assert_close(
        torch.tensor(DEPLOY_SETTINGS["target_offset_bounds"][0]),
        torch.maximum(bounds[0][0], -limit),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.tensor(DEPLOY_SETTINGS["target_offset_bounds"][1]),
        torch.minimum(bounds[1][0], limit),
        rtol=0,
        atol=0,
    )


# ── Hand-over gain ramp and control rate ────────────────────────────────────


def _standing_message():
    return SimpleNamespace(
        motor_state=[
            SimpleNamespace(q=q, dq=0.0, tau_est=0.0) for q in [0.0, 0.66, -1.36] * 4
        ],
        imu_state=SimpleNamespace(
            quaternion=[1.0, 0.0, 0.0, 0.0],
            gyroscope=[0.0, 0.0, 0.0],
            accelerometer=[0.0, 0.0, 9.81],
        ),
    )


def _ramp_controller(implementation, state="RECOVERY"):
    cfg = DeployConfig(implementation)
    controller = SimpleNamespace(
        cfg=cfg,
        rl_controller=SimpleNamespace(policy=torch.nn.Linear(58, 12)),
        remote_controller=SimpleNamespace(lin_vel_x=0.0, lin_vel_y=0.0, yaw_vel=0.0),
        last_lowstate_msg=_standing_message(),
        last_action=torch.zeros(2, 12),
        _state=SimpleNamespace(name=state),
    )
    for key, value in implementation.get_custom_buffers_dict().items():
        setattr(controller, key, value)
    return controller


class _ZeroEstimator(torch.nn.Module):
    config = {
        key: DEPLOY_SETTINGS["estimator"][key]
        for key in ("features", "feature_dims", "frames", "stride")
    }
    target_scale = torch.ones(4)

    def forward(self, window):
        return torch.tensor([[0.5, 0.0, 0.0, 0.0]]).expand(window.shape[0], -1)


def test_gain_schedule_falls_linearly_from_the_stand_to_the_trained_gains():
    implementation = Go2OscPushGlide()
    start = (implementation.gain_ramp_start_kp, implementation.gain_ramp_start_kd)
    trained = (implementation.kp, implementation.kd)
    assert start == (30.0, 2.0) and trained == (20.0, 0.5)
    assert implementation.gains_at(None) == start
    assert implementation.gains_at(0.0) == start
    half = implementation.gains_at(implementation.gain_ramp_seconds / 2)
    assert half == pytest.approx(((30.0 + 20.0) / 2, (2.0 + 0.5) / 2))
    assert implementation.gains_at(implementation.gain_ramp_seconds) == trained
    assert implementation.gains_at(10.0) == trained
    implementation.gain_ramp_seconds = 0.0
    assert implementation.gains_at(0.0) == trained


def test_runner_sends_the_ramped_gains_through_the_hand_over(capsys):
    implementation = Go2OscPushGlide()
    implementation.set_estimator(_ZeroEstimator())
    controller = _ramp_controller(implementation)
    dt = 1.0 / controller.cfg.ctrl_freq
    # Before the hand-over the lowcmd carries the stand gains.
    for step in range(10):
        implementation.update_custom_buffers(controller, step * dt)
        assert (controller.cfg.kp, controller.cfg.kd) == (30.0, 2.0)
    controller._state = SimpleNamespace(name="CUSTOM_CTRL")
    takeover = 10 * dt
    seen = []
    for step in range(int(2.0 / dt)):
        implementation.update_custom_buffers(controller, takeover + step * dt)
        seen.append((controller.cfg.kp, controller.cfg.kd))
    report = capsys.readouterr().out
    assert "go2osc gain ramp | kp 30 -> 20, kd 2 -> 0.5 over 1 s" in report
    assert seen[0] == (30.0, 2.0)
    kps = [kp for kp, _ in seen]
    assert all(a >= b for a, b in zip(kps, kps[1:]))  # never steps back up
    assert max(a - b for a, b in zip(kps, kps[1:])) <= 10.0 * dt + 1e-9  # no jump
    assert seen[-1] == (20.0, 0.5)
    # Leaving the policy (e.g. recovery) restores the stand gains, and a
    # new hand-over ramps again from the start.
    controller._state = SimpleNamespace(name="RECOVERY")
    implementation.update_custom_buffers(controller, 100.0)
    assert (controller.cfg.kp, controller.cfg.kd) == (30.0, 2.0)
    controller._state = SimpleNamespace(name="CUSTOM_CTRL")
    implementation.update_custom_buffers(controller, 101.0)
    assert (controller.cfg.kp, controller.cfg.kd) == (30.0, 2.0)


def test_runner_loop_runs_at_the_task_rate():
    implementation = Go2OscPushGlide()
    assert implementation.ctrl_freq == 50
    cfg = DeployConfig(implementation)
    assert cfg.ctrl_freq == 50
    assert DEPLOY_SETTINGS["dt"] == pytest.approx(1.0 / cfg.ctrl_freq)
    # Tasks that do not set a rate keep the runner's 100 Hz.
    from go2_deploy.utility.import_custom_impl import load_custom_impl

    assert DeployConfig(load_custom_impl("go2trot")).ctrl_freq == 100
