import torch

def quat_normalize(q, eps=1e-12):
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def quat_to_rotmat(q):
    """q: (..., 4), scalar-first. Returns R: (..., 3, 3)."""
    q = quat_normalize(q)
    w, x, y, z = q.unbind(dim=-1)

    return torch.stack([
        1 - 2*(y*y + z*z),  2*(x*y - w*z),      2*(x*z + w*y),
        2*(x*y + w*z),      1 - 2*(x*x + z*z),  2*(y*z - w*x),
        2*(x*z - w*y),      2*(y*z + w*x),      1 - 2*(x*x + y*y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)

def quat_derivative_body(q, omega):
    """
    q:     (..., 4), scalar-first
    omega: (..., 3), expressed in the body frame
    """
    w, x, y, z = q.unbind(dim=-1)
    wx, wy, wz = omega.unbind(dim=-1)

    return 0.5 * torch.stack([
        -x*wx - y*wy - z*wz,
         w*wx + y*wz - z*wy,
         w*wy + z*wx - x*wz,
         w*wz + x*wy - y*wx,
    ], dim=-1)

import math
import torch


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)

    return torch.stack(
        (
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ),
        dim=-1,
    )


def sample_hover_quaternions(
    batch_size: int,
    max_tilt: float,
    *,
    random_yaw: bool = True,
    device=None,
    dtype=torch.float32,
    generator=None,
) -> torch.Tensor:
    """
    Sample orientations within `max_tilt` radians of upright hover.

    Tilt directions are uniform in azimuth, and orientations are uniform
    with respect to solid angle over the corresponding spherical cap.
    """
    shape = (batch_size,)

    # Uniform spherical-cap sampling: cos(theta) ~ U(cos(max_tilt), 1).
    u = torch.rand(
        shape, device=device, dtype=dtype, generator=generator
    )
    cos_tilt = 1.0 - u * (1.0 - math.cos(max_tilt))
    tilt = torch.acos(cos_tilt)

    # Random horizontal rotation axis.
    azimuth = 2.0 * math.pi * torch.rand(
        shape, device=device, dtype=dtype, generator=generator
    )

    half_tilt = 0.5 * tilt
    q_tilt = torch.stack(
        (
            torch.cos(half_tilt),
            torch.sin(half_tilt) * torch.cos(azimuth),
            torch.sin(half_tilt) * torch.sin(azimuth),
            torch.zeros_like(tilt),
        ),
        dim=-1,
    )

    if not random_yaw:
        return q_tilt

    yaw = 2.0 * math.pi * torch.rand(
        shape, device=device, dtype=dtype, generator=generator
    )
    half_yaw = 0.5 * yaw

    q_yaw = torch.stack(
        (
            torch.cos(half_yaw),
            torch.zeros_like(yaw),
            torch.zeros_like(yaw),
            torch.sin(half_yaw),
        ),
        dim=-1,
    )

    return quat_mul(q_yaw, q_tilt)