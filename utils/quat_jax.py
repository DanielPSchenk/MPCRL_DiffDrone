import jax
import jax.numpy as jnp


def quat_normalize(q, eps=1e-12):
    norm = jnp.linalg.norm(q, axis=-1, keepdims=True)
    return q / jnp.maximum(norm, eps)


def quat_to_rotmat(q):
    """q: (..., 4), scalar-first. Returns (..., 3, 3)."""
    q = quat_normalize(q)
    w, x, y, z = jnp.moveaxis(q, -1, 0)

    entries = jnp.stack([
        1 - 2*(y*y + z*z),  2*(x*y - w*z),      2*(x*z + w*y),
        2*(x*y + w*z),      1 - 2*(x*x + z*z),  2*(y*z - w*x),
        2*(x*z - w*y),      2*(y*z + w*x),      1 - 2*(x*x + y*y),
    ], axis=-1)

    return entries.reshape(q.shape[:-1] + (3, 3))


def quat_derivative_body(q, omega):
    """
    q:     (..., 4), scalar-first
    omega: (..., 3), expressed in the body frame
    """
    w, x, y, z = jnp.moveaxis(q, -1, 0)
    wx, wy, wz = jnp.moveaxis(omega, -1, 0)

    return 0.5 * jnp.stack([
        -x*wx - y*wy - z*wz,
         w*wx + y*wz - z*wy,
         w*wy + z*wx - x*wz,
         w*wz + x*wy - y*wx,
    ], axis=-1)


def quat_mul(q1, q2):
    """Hamilton product for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = jnp.moveaxis(q1, -1, 0)
    w2, x2, y2, z2 = jnp.moveaxis(q2, -1, 0)

    return jnp.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)


def sample_hover_quaternions(
    key,
    batch_size: int,
    max_tilt: float,
    *,
    random_yaw: bool = True,
    dtype=jnp.float32,
):
    """
    Sample orientations within `max_tilt` radians of upright hover.

    Tilt directions are uniform in azimuth, and orientations are uniform
    over the corresponding spherical cap.

    Do not reuse `key` for another random operation.
    """
    key_tilt, key_azimuth, key_yaw = jax.random.split(key, 3)
    shape = (batch_size,)

    max_tilt = jnp.asarray(max_tilt, dtype=dtype)

    u = jax.random.uniform(key_tilt, shape, dtype=dtype)
    cos_tilt = 1.0 - u * (1.0 - jnp.cos(max_tilt))
    tilt = jnp.arccos(cos_tilt)

    azimuth = (
        2.0 * jnp.pi
        * jax.random.uniform(key_azimuth, shape, dtype=dtype)
    )

    half_tilt = 0.5 * tilt
    q_tilt = jnp.stack([
        jnp.cos(half_tilt),
        jnp.sin(half_tilt) * jnp.cos(azimuth),
        jnp.sin(half_tilt) * jnp.sin(azimuth),
        jnp.zeros_like(tilt),
    ], axis=-1)

    if not random_yaw:
        return q_tilt

    yaw = (
        2.0 * jnp.pi
        * jax.random.uniform(key_yaw, shape, dtype=dtype)
    )
    half_yaw = 0.5 * yaw

    q_yaw = jnp.stack([
        jnp.cos(half_yaw),
        jnp.zeros_like(yaw),
        jnp.zeros_like(yaw),
        jnp.sin(half_yaw),
    ], axis=-1)

    return quat_mul(q_yaw, q_tilt)