"""Migration contracts: team settings, EMA, physical friction and saved export."""

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from gym.envs.go2.go2osc_push_glide_deploy_config import (
    Go2OscPushGlideDeployCfg,
    Go2OscPushGlideDeployRunnerCfg,
)
from gym.utils.helpers import class_to_dict
from tests.unit_tests.test_go2osc_onboard import _make


def test_effective_config_preserves_team_settings_and_requested_rollout_size():
    source = json.loads(
        (Path(__file__).parent / "fixtures/go2osc_team_config.json").read_text()
    )
    actual = class_to_dict(Go2OscPushGlideDeployCfg())
    expected = source["env"]
    # The source's optional viewer model is unrelated to task physics/control.
    for asset in (actual["asset"], expected["asset"]):
        asset.pop("mujoco_visual_model", None)
        asset.pop("render_offscreen", None)
    assert actual == expected
    # The subsequent user change deliberately reduced sampling to 16 steps/env.
    source["runner"]["algorithm"]["rollout_size"] = 4096 * 16
    assert class_to_dict(Go2OscPushGlideDeployRunnerCfg()) == source["runner"]


def test_playback_ema_filters_clamped_targets_once_and_reset_preserves_other_rows():
    env, _, backend = _make()
    try:
        assert not hasattr(env, "_playback_ema_target")  # training remains unchanged
        previous = env.dof_pos_target.clone()
        env.configure_playback_ema(0.095)
        requested = torch.full_like(previous, 0.1)
        env.dof_pos_target.copy_(requested)
        env._limit_joint_targets()
        alpha = -math.expm1(-env.dt / 0.095)
        expected = alpha * requested + (1 - alpha) * previous
        torch.testing.assert_close(env.dof_pos_target, expected)
        # Previous applied targets, not raw policy outputs, enter the observation.
        torch.testing.assert_close(
            env.get_states(["dof_pos_target"]), expected / env.scales["dof_pos_target"]
        )
        env.dof_pos_target.copy_(requested)
        env._limit_joint_targets()
        torch.testing.assert_close(
            env.dof_pos_target, alpha * requested + (1 - alpha) * expected
        )
        saved = env._playback_ema_target.clone()
        env._reset_idx(torch.tensor([True, False, False, False]))
        torch.testing.assert_close(env._playback_ema_target[0], env.dof_pos_target[0])
        torch.testing.assert_close(env._playback_ema_target[1:], saved[1:])
        env.set_learning(True)
        assert not hasattr(env, "_playback_ema_target")
    finally:
        backend.close()


@pytest.mark.parametrize("private_models", [False, True])
def test_per_foot_friction_routes_to_each_environment_and_can_be_restored(
    private_models,
):
    def configure(cfg):
        cfg.domain_randomization.startup.contact_friction_range = [0.1, 1.0]
        cfg.domain_randomization.startup.link_mass_scale_range = (
            [0.9, 1.1] if private_models else None
        )

    env, _, backend = _make(edit=configure)
    try:
        ids = torch.tensor([1])
        table = torch.tensor([[0.2, 0.4, 0.6, 0.8]])
        baseline = backend.contact_friction.clone()
        geoms, columns = backend._geoms_by_body(env.feet_indices)
        backend.set_contact_friction_by_body(ids, env.feet_indices, table)
        backend._activate_domain(1)
        model = backend._models[1] if private_models else backend._mjm
        applied = torch.tensor(model.geom_friction[:, 0], dtype=torch.float)
        torch.testing.assert_close(applied[geoms], table[0, columns])
        assert model.geom_friction[0, 0] == pytest.approx(0.2)
        torch.testing.assert_close(backend.contact_friction[1], table.mean())
        torch.testing.assert_close(backend.contact_friction[0], baseline[0])
        backend.set_contact_friction(ids, torch.tensor([0.3]))
        backend._activate_domain(1)
        assert model.geom_friction[:, 0] == pytest.approx(0.3)
        with pytest.raises(ValueError, match="per environment and body"):
            backend.set_contact_friction_by_body(ids, env.feet_indices, table[:, :3])
    finally:
        backend.close()


def test_training_snapshot_resume_and_export_use_saved_dependencies(
    tmp_path, monkeypatch
):
    from scripts import train
    from scripts.export_go2osc_bundle import build, export
    from gym.utils.task_registry import task_registry
    import go2_deploy.custom_implementation.go2osc_deploy as live_helpers

    initial, cfg, backend = _make()
    env_cfg = copy.deepcopy(initial.cfg)
    backend.close()
    env_cfg.state_estimator.handover.start = 0
    env_cfg.state_estimator.handover.end = 1
    env_cfg.control.joint_target_ramp.start = 0
    env_cfg.control.joint_target_ramp.end = 1
    cfg.algorithm.rollout_size = 4 * 24
    cfg.algorithm.batch_size = 24
    cfg.algorithm.max_gradient_steps = 2
    cfg.actor.hidden_dims = [32]
    cfg.critic.hidden_dims = [32]
    cfg.runner.max_iterations = 2
    cfg.runner.save_interval = 1
    log_dir = tmp_path / "run"
    log_dir.mkdir()
    monkeypatch.setattr(
        task_registry,
        "set_log_dir_name",
        lambda config: setattr(config, "log_dir", str(log_dir)),
    )
    args = train.get_train_args(
        [
            "--task",
            "go2osc_push_glide_deploy",
            "--headless",
            "--disable_wandb",
            "--seed",
            "5",
        ]
    )
    _, runner = train.setup(args, env_cfg, cfg)
    try:
        runner.learn()
        assert runner.env.estimator.updates > 0
        assert runner.num_steps_per_env == 24
        checkpoint = log_dir / "model_2.pt"
        state = torch.load(checkpoint, weights_only=True)
        assert "env_state_dict" in state
        assert torch.isfinite(
            torch.cat([v.flatten() for v in runner.alg.actor.parameters()])
        ).all()
        recorded = json.loads((log_dir / "effective_config.json").read_text())
        assert recorded["train_config"]["actor"]["hidden_dims"] == [32]
        assert (log_dir / "files/gym/envs/go2/go2osc_push_glide_deploy.py").is_file()
        assert (
            log_dir / "files/go2_deploy/custom_implementation/go2osc_deploy.py"
        ).is_file()
        estimator_weights = {
            k: v.clone() for k, v in runner.env.estimator.model.state_dict().items()
        }
        runner.it = 0
        runner.load(checkpoint)
        assert runner.it == 2 and runner.env.estimate_share == 1.0
        for key, value in runner.env.estimator.model.state_dict().items():
            torch.testing.assert_close(value, estimator_weights[key])
    finally:
        runner.env._backend.close()

    # A live-source sentinel must NOT reach reconstruction or exported settings.
    original_geometry = live_helpers.leg_geometry
    monkeypatch.setattr(
        live_helpers,
        "leg_geometry",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("live helper leaked")),
    )
    # --original_cfg resumes carry a separate old config snapshot. Export must
    # use the implementation actually saved in this run and its effective cfg.
    carried = log_dir / "files/original_cfg/gym/envs"
    carried.mkdir(parents=True)
    (carried / "__init__.py").write_text("raise AssertionError('old task leaked')")
    rebuilt, loaded = build("go2osc_push_glide_deploy", checkpoint)
    try:
        assert loaded.it == 2
        assert rebuilt.estimator.model.config["hidden_dims"] == [16]
        assert loaded.alg.actor.NN[0].out_features == 32
        assert rebuilt.estimate_share == 1.0
        assert rebuilt.estimator.updates == runner.env.estimator.updates
        assert not loaded.alg.optimizer.state
        assert not rebuilt.estimator.optimizer.state
        for key, value in rebuilt.estimator.model.state_dict().items():
            torch.testing.assert_close(value, estimator_weights[key])
        # Export uses settings captured while the snapshot imports were active.
        export(rebuilt, loaded, tmp_path / "bundle", checkpoint)
        settings = json.loads((tmp_path / "bundle/go2osc_onboard.json").read_text())
        assert settings["leg_geometry"] == original_geometry()
        metadata = json.loads((tmp_path / "bundle/deploy_meta.json").read_text())
        assert metadata["exp_moving_avg"] is True
        assert metadata["ema_time_const"] == 0.095
        from go2_deploy.policy_bundle import load_bundle

        policy, deploy_cfg = load_bundle(tmp_path / "bundle")
        assert policy(torch.zeros(58)).shape == (12,)
        assert deploy_cfg.exp_moving_avg is True
    finally:
        rebuilt._backend.close()


def test_per_foot_friction_reaches_physical_contacts():
    def configure(cfg):
        cfg.domain_randomization.startup.contact_friction_range = [0.1, 1.0]
        cfg.domain_randomization.startup.link_mass_scale_range = None
        cfg.control.stiffness = {"hip": 100.0, "thigh": 100.0, "calf": 100.0}
        cfg.control.damping = {"hip": 3.0, "thigh": 3.0, "calf": 3.0}

    env, _, backend = _make(edit=configure)
    try:
        table = torch.tensor([[0.2, 0.4, 0.6, 0.8]])
        backend.set_contact_friction_by_body(torch.tensor([1]), env.feet_indices, table)
        geoms, columns = backend._geoms_by_body(env.feet_indices)
        for _ in range(100):
            env.commands.zero_()
            env.step()
        assert not env.terminated.any()
        found = {}
        data = backend._datas[1]
        for pair, friction in zip(data.contact.geom, data.contact.friction):
            for geom in pair:
                if geom in geoms and 0 in pair:
                    found[int(columns[list(geoms).index(geom)])] = float(friction[0])
        assert found == pytest.approx({0: 0.2, 1: 0.4, 2: 0.6, 3: 0.8})
    finally:
        backend.close()


def test_actuation_delay_selects_targets_at_physics_substeps():
    def configure(cfg):
        cfg.control.actuation_delay_range = [0.02, 0.02]

    env, _, backend = _make(edit=configure)
    try:
        env._target_history.zero_()
        for value in (0.1, 0.2):
            env.dof_pos_target.fill_(value)
            env._record_joint_targets()
        # 20 ms means ten 2-ms physical steps, or two actor periods.
        env._actuation_delay_steps.fill_(10)
        env._physics_step_in_control_step = 0
        torch.testing.assert_close(
            env._joint_position_target(), torch.zeros_like(env.dof_pos_target)
        )
        env._physics_step_in_control_step = 5
        torch.testing.assert_close(
            env._joint_position_target(), torch.full_like(env.dof_pos_target, 0.1)
        )
        env._physics_step_in_control_step = 10
        torch.testing.assert_close(
            env._joint_position_target(), torch.full_like(env.dof_pos_target, 0.2)
        )
    finally:
        backend.close()


def test_legacy_go2trot_bundle_keeps_defaults_and_metadata_scaling(tmp_path):
    from go2_deploy.deploy_config import DeployConfig
    from go2_deploy.policy_bundle import export_bundle, load_bundle
    from go2_deploy.utility.import_custom_impl import load_custom_impl
    from learning.modules import Actor

    cfg = DeployConfig(load_custom_impl("go2trot"))
    actor = Actor(cfg.obs_dim(), 12, [8], normalize_obs=False).eval()
    export_bundle(actor, cfg, tmp_path)
    path = tmp_path / "deploy_meta.json"
    metadata = json.loads(path.read_text())
    for name in ("ctrl_freq", "exp_moving_avg", "ema_time_const"):
        del metadata[name]  # pre-migration bundle format
    metadata["scaling"]["dof_pos_target"] = [0.1] * 12
    path.write_text(json.dumps(metadata))
    policy, loaded = load_bundle(tmp_path)
    assert loaded.ctrl_freq == 100
    assert loaded.kp == 30 and loaded.kd == 2
    assert loaded.exp_moving_avg is True
    assert loaded.ema_time_const == 0.095
    assert loaded.DeployScaling.dof_pos_target == [0.1] * 12
    assert policy(torch.zeros(loaded.obs_dim())).shape == (12,)
    assert {p.name for p in tmp_path.iterdir()} == {"policy.pt", "deploy_meta.json"}
