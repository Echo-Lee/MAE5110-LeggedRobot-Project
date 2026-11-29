"""Extreme probability ratios and invalid gradients must not corrupt weights."""

import importlib

import pytest
import torch
from tensordict import TensorDict

from learning.algorithms.ppo2 import PPO2
from learning.modules import Actor, Critic


def _algorithm():
    torch.manual_seed(7)
    return PPO2(
        Actor(3, 2, [8], normalize_obs=False),
        Critic(3, [8], normalize_obs=False),
        batch_size=4,
        max_gradient_steps=1,
    )


def test_extreme_log_probability_change_keeps_actor_update_finite(monkeypatch):
    module = importlib.import_module("learning.algorithms.ppo2")
    original = module.create_uniform_generator

    def shifted(data, *args, **kwargs):
        for batch in original(data, *args, **kwargs):
            batch["old_actions_log_prob_batch"] -= 1000
            yield batch

    monkeypatch.setattr(module, "create_uniform_generator", shifted)
    algorithm = _algorithm()
    data = TensorDict(
        {
            "actor_obs": torch.randn(2, 2, 3),
            "actions": torch.zeros(2, 2, 2),
            "advantages": -torch.ones(2, 2, 1),
        },
        batch_size=(2, 2),
    )
    algorithm.update_actor(data)
    assert torch.isfinite(torch.tensor(algorithm.mean_surrogate_loss))
    assert algorithm.skipped_updates == 0
    assert all(torch.isfinite(value).all() for value in algorithm.actor.parameters())


def test_nonfinite_critic_gradient_leaves_weights_and_optimizer_unchanged():
    algorithm = _algorithm()
    before = {
        name: value.clone() for name, value in algorithm.critic.state_dict().items()
    }
    data = TensorDict(
        {
            "critic_obs": torch.randn(2, 2, 3),
            "values": torch.zeros(2, 2, 1),
            "returns": torch.full((2, 2, 1), 1e30),
        },
        batch_size=(2, 2),
    )
    with pytest.raises(FloatingPointError, match="All critic minibatches"):
        algorithm.update_critic(data)
    assert algorithm.skipped_updates == 1
    assert not algorithm.critic_optimizer.state
    for name, value in algorithm.critic.state_dict().items():
        torch.testing.assert_close(value, before[name])
