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