"""Matplotlib visualization for scenes from :mod:`jax_scene_geometry`."""

from __future__ import annotations

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .jax_scene_geometry import Cylinders, LimitPlanes, Spheres


_BOX_EDGES = (
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
)


def _quaternion_matrix_wxyz(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
            [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
            [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
        ]
    )


def _plane_box_polygon(normal, offset, lower, upper, tol=1e-9):
    """Return the ordered intersection polygon of a plane and an AABB."""
    corners = np.array(
        [[x, y, z] for x in (lower[0], upper[0])
                   for y in (lower[1], upper[1])
                   for z in (lower[2], upper[2])]
    )
    # Reorder binary xyz corners to match _BOX_EDGES indexing.
    corners = corners[[0, 1, 2, 3, 4, 5, 6, 7]]
    signed = corners @ normal - offset
    points = []
    for i, j in _BOX_EDGES:
        p0, p1 = corners[i], corners[j]
        s0, s1 = signed[i], signed[j]
        if abs(s0) <= tol:
            points.append(p0)
        if abs(s1) <= tol:
            points.append(p1)
        if s0 * s1 < -(tol * tol):
            points.append(p0 + (s0 / (s0 - s1)) * (p1 - p0))

    if len(points) < 3:
        return None
    points = np.unique(np.round(np.asarray(points), decimals=12), axis=0)
    if len(points) < 3:
        return None

    center = points.mean(axis=0)
    helper = np.eye(3)[np.argmin(np.abs(normal))]
    axis_u = np.cross(normal, helper)
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    relative = points - center
    angle = np.arctan2(relative @ axis_v, relative @ axis_u)
    return points[np.argsort(angle)]


def _triangulate_grid(grid):
    """Split every quad of an ``(M,N,3)`` grid into two triangles."""
    triangles = []
    for i in range(grid.shape[0] - 1):
        for j in range(grid.shape[1] - 1):
            p00, p01 = grid[i, j], grid[i, j + 1]
            p10, p11 = grid[i + 1, j], grid[i + 1, j + 1]
            triangles.extend(((p00, p10, p11), (p00, p11, p01)))
    return triangles


def _subdivide_triangle(a, b, c, resolution):
    """Exactly tile one triangle with ``resolution**2`` smaller triangles."""
    point = lambda i, j: a + (i / resolution) * (b - a) + (j / resolution) * (c - a)
    triangles = []
    for i in range(resolution):
        for j in range(resolution - i):
            triangles.append((point(i, j), point(i + 1, j), point(i, j + 1)))
            if j < resolution - i - 1:
                triangles.append(
                    (point(i + 1, j), point(i + 1, j + 1), point(i, j + 1))
                )
    return triangles


def plot_scene(
    ax,
    scene,
    a: float,
    *,
    cube_lower=None,
    sphere_resolution: int = 24,
    cylinder_resolution: int = 32,
    plane_resolution: int = 10,
    sphere_color="tab:blue",
    cylinder_color="tab:orange",
    plane_color="tab:green",
    alpha: float = 0.45,
):
    """Plot scene geometry on an existing Matplotlib 3D axes.

    ``scene`` may contain any subset of ``cylinders``, ``spheres``, and
    ``limit_planes``.  The displayed cube has side length ``a``.  By default it covers
    ``[-a/2,a/2] x [-a/2,a/2] x [0,a]``.  Each limit plane is clipped exactly
    to this cube.  Obstacles themselves are not clipped.

    The function converts JAX arrays to NumPy and is visualization-only; it is
    intentionally not JIT-compatible.
    """
    if cube_lower is None:
        cube_lower = np.array([-a / 2, -a / 2, 0.0])
    else:
        cube_lower = np.asarray(cube_lower, dtype=float)
    cube_upper = cube_lower + a

    cylinders = scene.get("cylinders")
    spheres = scene.get("spheres")
    limit_planes = scene.get("limit_planes")

    # Put every face in one collection.  Poly3DCollection can then sort all
    # obstacle and plane faces together whenever the camera changes.  Separate
    # plot_surface collections can only be sorted as whole objects.
    faces = []
    face_colors = []

    sphere_centers = np.empty((0, 3)) if spheres is None else np.asarray(spheres.center)
    sphere_radii = np.empty((0,)) if spheres is None else np.asarray(spheres.radius)
    u = np.linspace(0.0, 2.0 * np.pi, sphere_resolution)
    v = np.linspace(0.0, np.pi, sphere_resolution // 2 + 1)
    u_grid, v_grid = np.meshgrid(u, v)
    unit_sphere = np.stack(
        (
            np.cos(u_grid) * np.sin(v_grid),
            np.sin(u_grid) * np.sin(v_grid),
            np.cos(v_grid),
        ),
        axis=-1,
    )
    for center, radius in zip(sphere_centers, sphere_radii):
        xyz = center + radius * unit_sphere
        new_faces = _triangulate_grid(xyz)
        faces.extend(new_faces)
        face_colors.extend([sphere_color] * len(new_faces))

    theta = np.linspace(0.0, 2.0 * np.pi, cylinder_resolution)
    cylinder_centers = np.empty((0, 3)) if cylinders is None else np.asarray(cylinders.center)
    cylinder_quaternions = np.empty((0, 4)) if cylinders is None else np.asarray(cylinders.quaternion)
    cylinder_radii = np.empty((0,)) if cylinders is None else np.asarray(cylinders.radius)
    cylinder_half_lengths = np.empty((0,)) if cylinders is None else np.asarray(cylinders.half_length)
    for center, quaternion, radius, half_length in zip(
        cylinder_centers, cylinder_quaternions, cylinder_radii, cylinder_half_lengths
    ):
        rotation = _quaternion_matrix_wxyz(quaternion)

        # Curved side in the cylinder's local frame.
        theta_grid, z_grid = np.meshgrid(theta, [-half_length, half_length])
        local_side = np.stack(
            (radius * np.cos(theta_grid), radius * np.sin(theta_grid), z_grid), axis=-1
        )
        side = local_side @ rotation.T + center
        new_faces = _triangulate_grid(side)
        faces.extend(new_faces)
        face_colors.extend([cylinder_color] * len(new_faces))

        # Two caps, triangulated as fans.
        for z in (-half_length, half_length):
            local_center = np.array([0.0, 0.0, z])
            local_ring = np.stack(
                (radius * np.cos(theta), radius * np.sin(theta), np.full_like(theta, z)),
                axis=-1,
            )
            cap_center = local_center @ rotation.T + center
            cap_ring = local_ring @ rotation.T + center
            new_faces = [
                (cap_center, cap_ring[j], cap_ring[j + 1])
                for j in range(len(theta) - 1)
            ]
            faces.extend(new_faces)
            face_colors.extend([cylinder_color] * len(new_faces))

    plane_normals = np.empty((0, 3)) if limit_planes is None else np.asarray(limit_planes.normal, dtype=float)
    plane_offsets = np.empty((0,)) if limit_planes is None else np.asarray(limit_planes.offset, dtype=float)
    for normal, offset in zip(plane_normals, plane_offsets):
        norm = np.linalg.norm(normal)
        if norm == 0:
            continue
        normal = normal / norm
        polygon = _plane_box_polygon(normal, offset, cube_lower, cube_upper)
        if polygon is not None:
            # A single large plane polygon cannot be correctly ordered against
            # an object that spans its average depth, so tessellate it.
            new_faces = []
            for i in range(1, len(polygon) - 1):
                new_faces.extend(
                    _subdivide_triangle(
                        polygon[0], polygon[i], polygon[i + 1], plane_resolution
                    )
                )
            faces.extend(new_faces)
            face_colors.extend([plane_color] * len(new_faces))

    if faces:
        collection = Poly3DCollection(
            faces,
            facecolors=face_colors,
            edgecolors="none",
            alpha=alpha,
            zsort="average",
        )
        ax.add_collection3d(collection)

    ax.set_xlim(cube_lower[0], cube_upper[0])
    ax.set_ylim(cube_lower[1], cube_upper[1])
    ax.set_zlim(cube_lower[2], cube_upper[2])
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    return ax

