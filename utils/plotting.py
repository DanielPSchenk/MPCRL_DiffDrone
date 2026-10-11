import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
def plot_disk(
    ax,
    m,
    x,
    y,
    radius=1.0,
    resolution=64,
    color="tab:blue",
    alpha=0.5,
):
    m = np.asarray(m)
    x = np.asarray(x)
    y = np.asarray(y)

    # Orthonormal basis for span(x, y).
    x_hat = x / np.linalg.norm(x)

    y_orthogonal = y - np.dot(y, x_hat) * x_hat
    y_norm = np.linalg.norm(y_orthogonal)

    if y_norm < 1e-12:
        raise ValueError("x and y must not be collinear")

    y_hat = y_orthogonal / y_norm

    theta = np.linspace(0.0, 2.0 * np.pi, resolution, endpoint=False)

    vertices = (
        m[None, :]
        + radius * np.cos(theta)[:, None] * x_hat[None, :]
        + radius * np.sin(theta)[:, None] * y_hat[None, :]
    )

    disk = Poly3DCollection(
        [vertices],
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
    )

    ax.add_collection3d(disk)
    return disk