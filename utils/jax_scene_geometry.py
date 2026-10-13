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

from typing import Mapping, NamedTuple

import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.special import logsumexp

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


Scene = Mapping[str, object]


def _scene_objects(scene: Scene, dtype):
    """Resolve optional scene entries to correctly shaped empty pytrees."""
    cylinders = scene.get(
        "cylinders",
        Cylinders(
            jnp.empty((0, 3), dtype=dtype),
            jnp.empty((0, 4), dtype=dtype),
            jnp.empty((0,), dtype=dtype),
            jnp.empty((0,), dtype=dtype),
        ),
    )
    spheres = scene.get(
        "spheres",
        Spheres(jnp.empty((0, 3), dtype=dtype), jnp.empty((0,), dtype=dtype)),
    )
    limit_planes = scene.get(
        "limit_planes",
        LimitPlanes(jnp.empty((0, 3), dtype=dtype), jnp.empty((0,), dtype=dtype)),
    )
    return cylinders, spheres, limit_planes


def _normalize(x: Array, eps: float) -> Array:
    # Unlike maximum(norm(x), eps), this has a finite VJP at x == 0.
    denominator = jnp.sqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps**2)
    return x / denominator


def _normalize_quaternion(q: Array, eps: float) -> Array:
    denominator = jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + eps**2)
    return q / denominator


def _safe_norm(x: Array, axis: int, eps: float) -> Array:
    """Smooth Euclidean norm with a finite derivative at zero."""
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps**2)


def _quat_rotate(q: Array, v: Array) -> Array:
    """Rotate v by scalar-first unit quaternion q; leading axes broadcast."""
    qw = q[..., :1]
    qv = q[..., 1:]
    uv = jnp.cross(qv, v)
    return v + 2.0 * (qw * uv + jnp.cross(qv, uv))


def _quat_inverse_rotate(q: Array, v: Array) -> Array:
    return _quat_rotate(jnp.concatenate((q[..., :1], -q[..., 1:]), axis=-1), v)


def _quat_to_matrix(q: Array) -> Array:
    """Convert scalar-first unit quaternions to rotation matrices."""
    w, x, y, z = jnp.moveaxis(q, -1, 0)
    return jnp.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def random_spheres(
    key: Array,
    n: int,
    lower: Array,
    upper: Array,
    max_volume_fraction: float,
    *,
    min_relative_radius: float = 0.5,
) -> Spheres:
    """Sample ``n`` spheres contained in an axis-aligned box.

    Radii start as uniform relative weights in ``[min_relative_radius, 1]``
    and are scaled together.  Their summed volume is at most
    ``max_volume_fraction * prod(upper-lower)``.  Intersections are ignored.

    ``n`` must be a positive static integer when this function is jitted.
    ``0 < max_volume_fraction <= 1`` and ``0 < min_relative_radius <= 1`` are
    caller-side preconditions.
    """
    size_key, center_key = random.split(key)
    box_size = upper - lower
    weights = random.uniform(
        size_key, (n,), minval=min_relative_radius, maxval=1.0, dtype=lower.dtype
    )
    target_volume = max_volume_fraction * jnp.prod(box_size)
    volume_scale = jnp.cbrt(target_volume / ((4.0 / 3.0) * jnp.pi * jnp.sum(weights**3)))
    fit_scale = jnp.min(0.5 * box_size) / jnp.max(weights)
    scale = jnp.minimum(volume_scale, fit_scale)
    radius = scale * weights
    u = random.uniform(center_key, (n, 3), dtype=lower.dtype)
    center = lower + radius[:, None] + u * (box_size - 2.0 * radius[:, None])
    return Spheres(center=center, radius=radius)


def random_cylinders(
    key: Array,
    n: int,
    lower: Array,
    upper: Array,
    max_volume_fraction: float,
    *,
    min_relative_radius: float = 0.5,
    min_relative_half_length: float = 0.5,
) -> Cylinders:
    """Sample randomly oriented, capped cylinders contained in a box.

    Radius and half-length weights are sampled independently, then all linear
    dimensions are scaled by one common factor.  The summed cylinder volume is
    at most ``max_volume_fraction * prod(upper-lower)``; intersections are not
    subtracted.  Uniform normalized Gaussian quaternions give uniform rotations.

    ``n`` must be a positive static integer when this function is jitted.
    Fractions and relative lower bounds must be in ``(0, 1]``.
    """
    radius_key, length_key, quat_key, center_key = random.split(key, 4)
    box_size = upper - lower
    radius_weight = random.uniform(
        radius_key, (n,), minval=min_relative_radius, maxval=1.0, dtype=lower.dtype
    )
    length_weight = random.uniform(
        length_key,
        (n,),
        minval=min_relative_half_length,
        maxval=1.0,
        dtype=lower.dtype,
    )
    quaternion = _normalize_quaternion(random.normal(quat_key, (n, 4), dtype=lower.dtype), 1e-9)

    target_volume = max_volume_fraction * jnp.prod(box_size)
    # V = pi*r^2*(2*h), and r/h each scale linearly.
    volume_scale = jnp.cbrt(
        target_volume / (2.0 * jnp.pi * jnp.sum(radius_weight**2 * length_weight))
    )

    # World AABB half-extents of each rotated unit-scale cylinder bounding box.
    local_extent = jnp.stack((radius_weight, radius_weight, length_weight), axis=-1)
    world_extent_per_unit_scale = jnp.einsum(
        "nij,nj->ni", jnp.abs(_quat_to_matrix(quaternion)), local_extent
    )
    fit_scale = jnp.min(
        (0.5 * box_size[None, :]) / jnp.maximum(world_extent_per_unit_scale, 1e-9)
    )
    scale = jnp.minimum(volume_scale, fit_scale)
    radius = scale * radius_weight
    half_length = scale * length_weight
    extent = scale * world_extent_per_unit_scale

    u = random.uniform(center_key, (n, 3), dtype=lower.dtype)
    center = lower + extent + u * (box_size - 2.0 * extent)
    return Cylinders(center, quaternion, radius, half_length)


def _cylinder_sdf_points(points: Array, cylinders: Cylinders, eps: float) -> Array:
    """SDF for every point/cylinder pair: points (...,3) -> (...,Nc)."""
    cq = _normalize_quaternion(cylinders.quaternion, eps)
    rel = points[..., None, :] - cylinders.center
    local = _quat_inverse_rotate(cq, rel)
    d = jnp.stack(
        (
            _safe_norm(local[..., :2], axis=-1, eps=eps) - cylinders.radius,
            jnp.abs(local[..., 2]) - cylinders.half_length,
        ),
        axis=-1,
    )
    # The exact norm(max(d, 0)) has an undefined VJP everywhere inside the
    # cylinder because its input is [0, 0].  The regularized norm adds at most
    # eps to the distance while keeping the gradient finite.
    outside = _safe_norm(jnp.maximum(d, 0.0), axis=-1, eps=eps)
    return jnp.minimum(jnp.maximum(d[..., 0], d[..., 1]), 0.0) + outside


def _sphere_sdf_points(points: Array, spheres: Spheres, eps: float) -> Array:
    # A fixed floor avoids the undefined norm gradient at a sphere center.
    return _safe_norm(
        points[..., None, :] - spheres.center, axis=-1, eps=eps
    ) - spheres.radius


def _plane_sdf_points(points: Array, planes: LimitPlanes, eps: float) -> Array:
    n = _normalize(planes.normal, eps)
    return jnp.einsum("...d,nd->...n", points, n) - planes.offset


def scene_sdf(
    p: Array,
    scene: Scene,
    *,
    eps: float = 1e-6,
) -> Array:
    """Return signed clearance at each p for a scene dictionary, shape ``(B,)``.

    ``scene`` may contain ``cylinders``, ``spheres``, and ``limit_planes``.
    Every key is optional.  The exact union uses a hard minimum and is only
    piecewise differentiable.  An empty scene returns ``+inf``.
    """
    cylinders, spheres, limit_planes = _scene_objects(scene, p.dtype)
    candidates = [jnp.full(p.shape[:-1] + (1,), jnp.inf, dtype=p.dtype)]
    candidates += [
        _cylinder_sdf_points(p, cylinders, eps),
        _sphere_sdf_points(p, spheres, eps),
        _plane_sdf_points(p, limit_planes, eps),
    ]
    return jnp.min(jnp.concatenate(candidates, axis=-1), axis=-1)


def _ray_spheres(
    origin: Array,
    direction: Array,
    spheres: Spheres,
    tangent_eps: float,
) -> Array:
    # origin/direction: (B,R,3); result: (B,R,Ns)
    rel = origin[..., None, :] - spheres.center
    d = direction[..., None, :]
    b = jnp.sum(rel * d, axis=-1)
    c = jnp.sum(rel * rel, axis=-1) - spheres.radius**2
    disc = b * b - c  # direction is unit length
    # Smooth the root near tangency and bound its derivative by
    # 1 / (2*sqrt(tangent_eps)).  Hit existence remains a hard decision.
    root = jnp.sqrt(jnp.maximum(disc, 0.0) + tangent_eps)
    t0, t1 = -b - root, -b + root
    t = jnp.where(t0 >= 0.0, t0, jnp.where(t1 >= 0.0, t1, jnp.inf))
    t = jnp.where(disc > 0.0, t, jnp.inf)
    return jnp.where(c <= 0.0, 0.0, t)


def _ray_cylinders(
    origin: Array,
    direction: Array,
    cylinders: Cylinders,
    eps: float,
    tangent_eps: float,
) -> Array:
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
    root = jnp.sqrt(jnp.maximum(disc, 0.0) + tangent_eps)
    side_roots = jnp.stack(((-b - root) / safe_a, (-b + root) / safe_a), axis=-1)
    side_z = o[..., 2, None] + side_roots * d[..., 2, None]
    side_valid = (
        (a[..., None] > eps)
        & (disc[..., None] > 0.0)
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
    scene: Scene,
    *,
    max_dist: float = 1e3,
    eps: float = 1e-6,
    tangent_eps: float = 1e-4,
    softmin_temperature: float = 2e-2,
) -> Array:
    """Return first-hit distances with shape ``(B, R)``.

    ``p`` is ``(B,3)``, ``q`` is ``(B,4)``, and body-frame ray directions are
    ``(R,3)``. ``scene`` may contain any subset of ``cylinders``, ``spheres``,
    and ``limit_planes``. Directions need not be normalized, but must be nonzero.

    Intersection roots use ``tangent_eps`` to bound gradients near grazing
    hits. Candidate surfaces are blended with a soft minimum of temperature
    ``softmin_temperature``. Rays with no hit inside ``max_dist`` return the
    constant ``max_dist`` and have exactly zero geometry gradient.
    """
    cylinders, spheres, limit_planes = _scene_objects(scene, p.dtype)
    q = _normalize_quaternion(q, eps)
    directions_body = _normalize(rangefinder_directions_body, eps)
    direction = _quat_rotate(q[:, None, :], directions_body[None, :, :])
    origin = jnp.broadcast_to(p[:, None, :], direction.shape)

    hits = [jnp.full(origin.shape[:-1] + (1,), max_dist, dtype=p.dtype)]
    hits += [
        _ray_cylinders(origin, direction, cylinders, eps, tangent_eps),
        _ray_spheres(origin, direction, spheres, tangent_eps),
        _ray_planes(origin, direction, limit_planes, eps),
    ]
    hits = jnp.concatenate(hits, axis=-1)
    hard_nearest = jnp.min(hits, axis=-1)
    soft_nearest = -softmin_temperature * logsumexp(
        -hits / softmin_temperature, axis=-1
    )

    # This hard validity mask is intentional.  In the false branch the output
    # is independent of all geometry, so missed and out-of-range rays inject
    # an exactly zero cotangent into position, attitude, and obstacle data.
    in_range = hard_nearest < max_dist
    distance = jnp.where(
        in_range,
        jnp.clip(soft_nearest, 0.0, max_dist),
        jax.lax.stop_gradient(jnp.asarray(max_dist, dtype=p.dtype)),
    )
    return distance

def frozen_hitpoint_raycast(
    p,
    q,
    ray_directions_body,
    scene,
    *,
    max_dist=5.0,
    eps=1e-6,
):
    # Prevent any analytic ray-intersection gradient.
    hard_depth = jax.lax.stop_gradient(
        raycast(
            p,
            q,
            ray_directions_body,
            scene,
            max_dist=max_dist,
        )
    )

    q_normalized = _normalize_quaternion(q, eps)
    directions_body = _normalize(ray_directions_body, eps)

    directions_world = _quat_rotate(
        q_normalized[:, None, :],
        directions_body[None, :, :],
    )

    # Freeze the correspondence between each ray and its current hit point.
    hit_point = jax.lax.stop_gradient(
        p[:, None, :]
        + hard_depth[..., None] * directions_world
    )

    displacement = p[:, None, :] - hit_point

    proxy_depth = jnp.sqrt(
        jnp.sum(displacement**2, axis=-1) + eps**2
    )

    # Do not assign surrogate gradients to misses, beyond-range hits, or rays
    # starting on/inside a surface.
    valid = jax.lax.stop_gradient(
        (hard_depth > eps) & (hard_depth < max_dist)
    )

    # Forward value: exactly hard_depth.
    # Backward value: proxy_depth gradient for valid rays, zero otherwise.
    return (
        hard_depth
        + valid * (proxy_depth - jax.lax.stop_gradient(proxy_depth))
    )