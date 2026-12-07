"""Go2Osc actor/estimator packaging around the unmodified BRG bundle API."""

import json
from pathlib import Path

import torch

from go2_deploy.custom_implementation.go2osc_push_glide_deploy import Go2OscPushGlide
from go2_deploy.deploy_config import DeployConfig
from go2_deploy.policy_bundle import export_bundle, load_bundle

ESTIMATOR_FILE = "estimator.pt"


def _restore_estimator(config, state):
    from learning.modules.history_estimator import HistoryStateEstimator

    model = HistoryStateEstimator(
        features=config["features"],
        feature_dims=config["feature_dims"],
        frames=config["frames"],
        stride=config["stride"],
        hidden_dims=config["hidden_dims"],
        activation=config["activation"],
    )
    model.load_state_dict(state)
    return model.cpu().eval()


def export_go2osc_bundle(checkpoint_path, out_dir):
    """Read one checkpoint once; restore architecture from its saved run config."""
    from gym.utils.original_cfg import load_original_cfgs_from_run
    from learning.modules.actor import Actor
    from scripts.export_go2_policy import git_commit

    checkpoint_path = Path(checkpoint_path).resolve()
    run_dir = checkpoint_path.parent
    custom = Go2OscPushGlide()
    env_cfg, train_cfg = load_original_cfgs_from_run(custom.task_name, run_dir)
    if env_cfg.control.ctrl_frequency != custom.ctrl_freq:
        raise ValueError("This Go2Osc deployment profile requires a 50 Hz policy")
    if list(train_cfg.actor.obs) != list(custom.obs_vector):
        raise ValueError("Saved actor observations differ from the Go2Osc CustomConfig")

    forward = env_cfg.commands.forward_uniform_range
    sideways, yaw = env_cfg.commands.ranges.lin_vel_y, env_cfg.commands.ranges.yaw_vel
    custom.command_range = [
        [float(forward[0]), -float(sideways), -float(yaw)],
        [float(forward[1]), float(sideways), float(yaw)],
    ]
    cfg = DeployConfig(custom)
    custom.configure_runner(cfg)
    cfg.validate()
    for name in cfg.obs_vector + ["dof_pos_target"]:
        trained = torch.as_tensor(getattr(env_cfg.scaling, name), dtype=torch.float)
        declared = torch.as_tensor(getattr(cfg.DeployScaling, name), dtype=torch.float)
        if not torch.equal(trained, declared):
            raise ValueError(f"Saved scaling for {name} differs from CustomConfig")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    actor = Actor(
        num_obs=cfg.obs_dim(),
        num_actions=12,
        hidden_dims=train_cfg.actor.hidden_dims,
        activation=train_cfg.actor.activation,
        normalize_obs=train_cfg.actor.normalize_obs,
    ).eval()
    actor.load_state_dict(checkpoint["actor_state_dict"])
    state = checkpoint["env_state_dict"]
    estimator = _restore_estimator(
        state["estimator_config"], state["state_estimator"]["model"]
    )
    custom.set_estimator(estimator)
    out_dir = Path(out_dir)
    meta_path = export_bundle(
        actor,
        cfg,
        str(out_dir),
        provenance={
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "iteration": checkpoint["iter"],
            "git_commit": git_commit(),
        },
    )
    # All buffers, including input_mean/input_std/target_scale, travel with it.
    torch.save(
        {
            "config": estimator.config,
            "state_dict": estimator.state_dict(),
        },
        out_dir / ESTIMATOR_FILE,
    )
    metadata = json.loads(Path(meta_path).read_text())
    metadata["estimator"] = {"file": ESTIMATOR_FILE}
    metadata["go2osc_command_range"] = custom.command_range
    Path(meta_path).write_text(json.dumps(metadata, indent=2))
    return Path(meta_path)


def load_go2osc_bundle(bundle_dir):
    """Attach the estimator and configure timing before MainController exists."""
    bundle_dir = Path(bundle_dir)
    metadata = json.loads((bundle_dir / "deploy_meta.json").read_text())
    custom = Go2OscPushGlide()
    if metadata["task_name"] != custom.task_name:
        raise ValueError("The Go2Osc deploy entry point requires a Go2Osc bundle")
    if "go2osc_command_range" in metadata:
        custom.command_range = metadata["go2osc_command_range"]
    else:
        # Earlier Osc bundles recorded symmetric UI limits only. Do not raise
        # their forward limit when the current task trains at a higher speed.
        limits = [
            metadata["command_limits"][name]
            for name in ("lin_vel_x", "lin_vel_y", "yaw_vel")
        ]
        low, high = custom.command_range
        custom.command_range = [
            [max(value, -limit) for value, limit in zip(low, limits)],
            [min(value, limit) for value, limit in zip(high, limits)],
        ]
    policy, cfg = load_bundle(str(bundle_dir), custom_impl=custom)
    payload = torch.load(
        bundle_dir / metadata["estimator"]["file"],
        map_location="cpu",
        weights_only=True,
    )
    estimator = _restore_estimator(payload["config"], payload["state_dict"])
    custom.set_estimator(estimator)
    custom.configure_runner(cfg)
    cfg.validate()
    return policy, cfg
