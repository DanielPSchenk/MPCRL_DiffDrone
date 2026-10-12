"""JAX-friendly analytic raycasting and signed distances for simple scenes.

Conventions
-----------
* Quaternions are scalar-first: ``(w, x, y, z)`` and rotate body -> world.
* A cylinder is finite, capped, and aligned with its local z-axis.  Its size is
  specified by ``radius`` and ``half_length``.
* A plane ``(normal, offset)`` defines the legal half-space
  ``dot(unit(normal), x) - offset >= 0``.  The other side is illegal.
* Scene SDF is positive in legal free space, zero on a boundary, and negative
  inside a solid obstacle or outside a world-limit plane.
* A ray starting in illegal space returns zero.  A miss returns ``max_dist``.

All obstacle counts are array dimensions and therefore static under ``jax.jit``.
Use zero-length arrays for an absent obstacle class.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

Array = jax.Array


class Cylinders(NamedTuple):
    center: Array       # (Nc, 3)
    quaternion: Array   # (Nc, 4), wxyz, local -> world
    radius: Array       # (Nc,)
    half_length: Array  # (Nc,)


class Spheres(NamedTuple):
    center: Array  # (Ns, 3)
    radius: Array  # (Ns,)


class LimitPlanes(NamedTuple):
    normal: Array  # (Np, 3), need not be normalized
    offset: Array  # (Np,), relative to the normalized normal


def _normalize(x: Array, eps: float) -> Array:
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), eps)


def _normalize_quaternion(q: Array, eps: float) -> Array:
    return q / jnp.maximum(jnp.linalg.norm(q, axis=-1, keepdims=True), eps)


def _quat_rotate(q: Array, v: Array) -> Array:
    """Rotate v by scalar-first unit quaternion q; leading axes broadcast."""
    qw = q[..., :1]
    qv = q[..., 1:]
    uv = jnp.cross(qv, v)
    return v + 2.0 * (qw * uv + jnp.cross(qv, uv))


def _quat_inverse_rotate(q: Array, v: Array) -> Array:
    return _quat_rotate(jnp.concatenate((q[..., :1], -q[..., 1:]), axis=-1), v)


def _cylinder_sdf_points(points: Array, cylinders: Cylinders, eps: float) -> Array:
    """SDF for every point/cylinder pair: points (...,3) -> (...,Nc)."""
    cq = _normalize_quaternion(cylinders.quaternion, eps)
    rel = points[..., None, :] - cylinders.center
    local = _quat_inverse_rotate(cq, rel)
    d = jnp.stack(
        (
            jnp.linalg.norm(local[..., :2], axis=-1) - cylinders.radius,
            jnp.abs(local[..., 2]) - cylinders.half_length,
        ),
        axis=-1,
    )
    return jnp.minimum(jnp.maximum(d[..., 0], d[..., 1]), 0.0) + jnp.linalg.norm(
        jnp.maximum(d, 0.0), axis=-1
    )


def _sphere_sdf_points(points: Array, spheres: Spheres) -> Array:
    return jnp.linalg.norm(points[..., None, :] - spheres.center, axis=-1) - spheres.radius


def _plane_sdf_points(points: Array, planes: LimitPlanes, eps: float) -> Array:
    n = _normalize(planes.normal, eps)
    return jnp.einsum("...d,nd->...n", points, n) - planes.offset


def scene_sdf(
    p: Array,
    cylinders: Cylinders,
    spheres: Spheres,
    limit_planes: LimitPlanes,
    *,
    eps: float = 1e-9,
) -> Array:
    """Return the scene signed clearance at each p, with shape ``(B,)``.

    The exact union uses a hard minimum and is only piecewise differentiable.
    """
    candidates = [jnp.full(p.shape[:-1] + (1,), jnp.inf, dtype=p.dtype)]
    candidates += [
        _cylinder_sdf_points(p, cylinders, eps),
        _sphere_sdf_points(p, spheres),
        _plane_sdf_points(p, limit_planes, eps),
    ]
    return jnp.min(jnp.concatenate(candidates, axis=-1), axis=-1)


def _ray_spheres(origin: Array, direction: Array, spheres: Spheres, eps: float) -> Array:
    # origin/direction: (B,R,3); result: (B,R,Ns)
    rel = origin[..., None, :] - spheres.center
    d = direction[..., None, :]
    b = jnp.sum(rel * d, axis=-1)
    c = jnp.sum(rel * rel, axis=-1) - spheres.radius**2
    disc = b * b - c  # direction is unit length
    root = jnp.sqrt(jnp.maximum(disc, 0.0))
    t0, t1 = -b - root, -b + root
    t = jnp.where(t0 >= 0.0, t0, jnp.where(t1 >= 0.0, t1, jnp.inf))
    t = jnp.where(disc >= 0.0, t, jnp.inf)
    return jnp.where(c <= 0.0, 0.0, t)


def _ray_cylinders(origin: Array, direction: Array, cylinders: Cylinders, eps: float) -> Array:
    # Transform every ray into every cylinder frame: (B,R,Nc,3).
    cq = _normalize_quaternion(cylinders.quaternion, eps)
    o = _quat_inverse_rotate(cq, origin[..., None, :] - cylinders.center)
    d = _quat_inverse_rotate(cq, jnp.broadcast_to(direction[..., None, :], o.shape))
    radius = cylinders.radius
    half_length = cylinders.half_length

    # Curved side: a*t^2 + 2*b*t + c = 0.
    a = jnp.sum(d[..., :2] ** 2, axis=-1)
    b = jnp.sum(o[..., :2] * d[..., :2], axis=-1)
    c = jnp.sum(o[..., :2] ** 2, axis=-1) - radius**2
    disc = b * b - a * c
    safe_a = jnp.where(a > eps, a, 1.0)
    root = jnp.sqrt(jnp.maximum(disc, 0.0))
    side_roots = jnp.stack(((-b - root) / safe_a, (-b + root) / safe_a), axis=-1)
    side_z = o[..., 2, None] + side_roots * d[..., 2, None]
    side_valid = (
        (a[..., None] > eps)
        & (disc[..., None] >= 0.0)
        & (side_roots >= 0.0)
        & (jnp.abs(side_z) <= half_length[..., None])
    )
    side_t = jnp.min(jnp.where(side_valid, side_roots, jnp.inf), axis=-1)

    # Circular end caps at local z = +/- half_length.
    dz = d[..., 2]
    safe_dz = jnp.where(jnp.abs(dz) > eps, dz, 1.0)
    cap_z = jnp.stack((-half_length, half_length), axis=-1)
    cap_t = (cap_z - o[..., 2, None]) / safe_dz[..., None]
    cap_xy = o[..., None, :2] + cap_t[..., None] * d[..., None, :2]
    cap_valid = (
        (jnp.abs(dz[..., None]) > eps)
        & (cap_t >= 0.0)
        & (jnp.sum(cap_xy**2, axis=-1) <= radius[..., None] ** 2)
    )
    cap_t = jnp.min(jnp.where(cap_valid, cap_t, jnp.inf), axis=-1)

    inside = (c <= 0.0) & (jnp.abs(o[..., 2]) <= half_length)
    return jnp.where(inside, 0.0, jnp.minimum(side_t, cap_t))


def _ray_planes(origin: Array, direction: Array, planes: LimitPlanes, eps: float) -> Array:
    # A hit occurs only when a legal point moves toward the illegal half-space.
    n = _normalize(planes.normal, eps)
    signed_origin = jnp.einsum("...d,nd->...n", origin, n) - planes.offset
    denom = jnp.einsum("...d,nd->...n", direction, n)
    safe_denom = jnp.where(jnp.abs(denom) > eps, denom, 1.0)
    t = -signed_origin / safe_denom
    valid = (signed_origin >= 0.0) & (denom < -eps) & (t >= 0.0)
    t = jnp.where(valid, t, jnp.inf)
    return jnp.where(signed_origin < 0.0, 0.0, t)


def raycast(
    p: Array,
    q: Array,
    rangefinder_directions_body: Array,
    cylinders: Cylinders,
    spheres: Spheres,
    limit_planes: LimitPlanes,
    *,
    max_dist: float = 1e3,
    eps: float = 1e-9,
) -> Array:
    """Return first-hit distances with shape ``(B, R)``.

    ``p`` is ``(B,3)``, ``q`` is ``(B,4)``, and body-frame ray directions are
    ``(R,3)``. Directions need not be normalized, but must be nonzero.
    """
    q = _normalize_quaternion(q, eps)
    directions_body = _normalize(rangefinder_directions_body, eps)
    direction = _quat_rotate(q[:, None, :], directions_body[None, :, :])
    origin = jnp.broadcast_to(p[:, None, :], direction.shape)

    hits = [jnp.full(origin.shape[:-1] + (1,), max_dist, dtype=p.dtype)]
    hits += [
        _ray_cylinders(origin, direction, cylinders, eps),
        _ray_spheres(origin, direction, spheres, eps),
        _ray_planes(origin, direction, limit_planes, eps),
    ]
    nearest = jnp.min(jnp.concatenate(hits, axis=-1), axis=-1)
    return jnp.clip(nearest, 0.0, max_dist)

