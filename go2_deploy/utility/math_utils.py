"""Deployment math with XYZW quaternions and no training dependencies."""

import torch


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by the inverse of quaternion q.  q is [x, y, z, w]."""
    q_w = q[..., 3:]  # [..., 1]
    q_vec = q[..., :3]  # [..., 3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * (q_vec * v).sum(dim=-1, keepdim=True) * 2.0
    return a - b + c
