"""MuJoCo Warp physics replayed as CUDA graphs matches eager execution.

GPU contact solving is not bitwise reproducible in either mode (atomic
accumulation order), so two eager backends started from one state also
drift apart by float noise. These tests start graph and eager backends from
an identical state and require them to agree to well within that noise,
including across resets and after friction and mass changes.
"""

import warnings

import pytest
import torch
import warp as wp

from gym.envs.base import mujoco_warp_backend as warp_module
from gym.envs.base.mujoco_warp_backend import MuJocoWarpBackend
from gym.envs.go2.go2osc_push_glide_deploy_config import Go2OscPushGlideDeployCfg

pytestmark = pytest.mark.warp

N = 32
DEVICE = "cuda:0"
DEFAULT_POSE = [0.0, 0.66, -1.36] * 4
# Several times the eager-vs-eager drift measured over 50 substeps.
TOLERANCE = {"qpos": 1e-4, "qvel": 1e-2, "xpos": 1e-4, "cfrc": 0.1}


def _make(graph, root_vel_x=0.0):
    if not torch.cuda.is_available():
        pytest.fail("Warp tests requested but CUDA is not available", pytrace=False)
    cfg = Go2OscPushGlideDeployCfg()
    cfg.mujoco.cuda_graph = graph
    backend = MuJocoWarpBackend()
    backend.setup(cfg, num_envs=N, device=DEVICE, task=None)
    assert backend._randomize_contact_friction and backend._randomize_link_mass
    _stand(backend, torch.ones(N, dtype=torch.bool, device=DEVICE), root_vel_x)
    return backend


def _stand(backend, mask, root_vel_x=0.0):
    pose = torch.tensor(DEFAULT_POSE, device=DEVICE)
    backend.dof_pos[mask] = pose
    backend.dof_vel[mask] = 0.0
    rs = backend.root_states
    rs[mask] = 0.0
    rs[mask, 2] = 0.34
    rs[mask, 6] = 1.0
    rs[mask, 7] = root_vel_x
    backend.reset_state(mask)


def _pd(backend, noise=0.0):
    pose = torch.tensor(DEFAULT_POSE, device=DEVICE)
    return 20.0 * (pose - backend.dof_pos) - 0.5 * backend.dof_vel + noise


def _native(backend):
    return {
        "qpos": backend._qpos_t,
        "qvel": backend._qvel_t,
        "warm": wp.to_torch(backend._d.qacc_warmstart),
        "xpos": backend._xpos_t,
        "cfrc": backend._cfrc_t,
    }


def _copy_state(source, target):
    for key in ("qpos", "qvel", "warm"):
        _native(target)[key].copy_(_native(source)[key])
    target._forward()
    target._sync_assembled_states()


def _assert_close(a, b, scale=1.0):
    A, B = _native(a), _native(b)
    torch.cuda.synchronize()
    for key, tolerance in TOLERANCE.items():
        gap = (A[key] - B[key]).abs().max().item()
        assert gap <= tolerance * scale, f"{key}: graph vs eager differ by {gap}"


def _settle(*backends, steps=100):
    for backend in backends:
        for _ in range(steps):
            backend.step(_pd(backend))


@pytest.fixture
def pair():
    eager, graph = _make(False), _make(True)
    try:
        _settle(eager, graph)
        assert graph.cuda_graphs_active and not eager.cuda_graphs_active
        yield eager, graph
    finally:
        eager.close()
        graph.close()


def _noise(steps, seed=0):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return [
        torch.randn(N, 12, device=DEVICE, generator=generator) for _ in range(steps)
    ]


@pytest.mark.parametrize("steps", [1, 5, 50])
def test_graph_steps_match_eager_steps(pair, steps):
    eager, graph = pair
    _copy_state(eager, graph)
    for noise in _noise(steps):
        eager.step(_pd(eager, noise))
        graph.step(_pd(graph, noise))
    _assert_close(eager, graph)


def test_graph_reset_matches_eager_reset(pair):
    eager, graph = pair
    _copy_state(eager, graph)
    half = torch.arange(N, device=DEVICE) % 2 == 0
    for backend in (eager, graph):
        _stand(backend, half)
        backend.root_states[half, 2] = 0.36
        backend.dof_pos[half, 1] += 0.1
        backend.reset_state(half)
    _assert_close(eager, graph)
    for noise in _noise(5, seed=1):
        eager.step(_pd(eager, noise))
        graph.step(_pd(graph, noise))
    _assert_close(eager, graph)


def _feet(backend):
    return torch.tensor(
        [i for i, name in enumerate(backend.body_names) if "foot" in name.lower()],
        device=DEVICE,
    )


def test_graph_sees_per_body_friction_changes():
    # Robots slide at 1 m/s: the deceleration depends on the foot friction.
    eager, graph, reference = (_make(g, root_vel_x=1.0) for g in (False, True, True))
    try:
        for backend in (eager, graph, reference):
            backend.step(_pd(backend))  # first step eager; captures the graphs
        _copy_state(eager, graph)
        _copy_state(eager, reference)
        half = torch.arange(N, device=DEVICE)[::2]
        feet = _feet(eager)
        low = torch.full((len(half), len(feet)), 0.05, device=DEVICE)
        for backend in (eager, graph):
            backend.set_contact_friction_by_body(half, feet, low)
        for _ in range(50):
            for backend in (eager, graph, reference):
                backend.step(_pd(backend))
        _assert_close(eager, graph)
        slid = graph.root_states[half, 7]
        held = reference.root_states[half, 7]
        assert (slid - held).mean() > 0.05, "low foot friction had no effect"
    finally:
        for backend in (eager, graph, reference):
            backend.close()


def test_graph_sees_link_mass_changes(pair):
    eager, graph = pair
    _copy_state(eager, graph)
    reference_height = graph.root_states[:, 2].clone()
    half = torch.arange(N, device=DEVICE)[::2]
    heavier = torch.full((len(half), eager.num_bodies), 1.4, device=DEVICE)
    for backend in (eager, graph):
        backend.set_link_mass_scale(half, heavier)
    _settle(eager, graph, steps=100)
    _assert_close(eager, graph, scale=5.0)
    sag = reference_height[half] - graph.root_states[half, 2]
    assert sag.mean() > 1e-3, "heavier links did not sag the stand"


def test_eager_can_be_forced_by_config_or_environment(monkeypatch):
    backend = _make(False)
    try:
        backend.step(_pd(backend))
        backend.step(_pd(backend))
        assert not backend.cuda_graphs_active
    finally:
        backend.close()
    monkeypatch.setenv(warp_module.CUDA_GRAPH_VARIABLE, "0")
    backend = _make(True)
    try:
        backend.step(_pd(backend))
        backend.step(_pd(backend))
        assert not backend.cuda_graphs_active
    finally:
        backend.close()


def test_failed_capture_warns_once_and_stays_eager(monkeypatch):
    class Refuse:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("no conditional graph nodes")

    monkeypatch.setattr(warp_module.wp, "ScopedCapture", Refuse)
    backend = _make(True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(5):
                backend.step(_pd(backend))
        messages = [str(w.message) for w in caught if "CUDA-graph" in str(w.message)]
        assert len(messages) == 1
        assert not backend.cuda_graphs_active
        torch.cuda.synchronize()
        assert torch.isfinite(backend.root_states).all()
    finally:
        backend.close()
