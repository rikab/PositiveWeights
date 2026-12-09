import numpy as np


# Minkowski dot product
def dot(p, q):
    return p[..., 0] * q[..., 0] - np.einsum('...k,...k->...', p[..., 1:], q[..., 1:])


# invariant s_ij = 2 p.q of massless momenta
def s_ij(p, q):
    return 2.0 * dot(p, q)


# matrix of pairwise s_ij
def pairwise_invariants(p):
    return s_ij(p[..., :, None, :], p[..., None, :, :])


# smallest pair invariant of each event
def smallest_invariant(p, Q):
    return np.min(pairwise_invariants(p) + np.eye(p.shape[-2]) * Q ** 2, axis=(-2, -1))


# three parton momenta at a Dalitz point
def events_from_dalitz(y13, y23, Q, backend=np):

    # energy fractions from the invariants
    y12 = 1.0 - y13 - y23
    x1 = 1.0 - y23
    x2 = 1.0 - y13
    x3 = y13 + y23

    # energies and quark antiquark opening angle
    E1, E2, E3 = 0.5 * Q * x1, 0.5 * Q * x2, 0.5 * Q * x3
    cos12 = backend.clip(1.0 - 2.0 * y12 / (x1 * x2), -1.0, 1.0)
    sin12 = backend.sqrt(backend.clip(1.0 - cos12 ** 2, 0.0, None))

    # quark, antiquark, and gluon momenta
    zero = backend.zeros_like(E1)
    p1 = backend.stack([E1, zero, zero, E1], axis=-1)
    p2 = backend.stack([E2, E2 * sin12, zero, E2 * cos12], axis=-1)
    p3 = backend.stack([E3, -E2 * sin12, zero, -E1 - E2 * cos12], axis=-1)

    return backend.stack([p1, p2, p3], axis=-2)


# Lorentz boost by velocity beta
def boost(p, beta, eps=1e-15):

    # gamma with beta^2 kept below 1
    beta_squared = np.clip(np.sum(beta * beta, axis=-1, keepdims=True), 0.0, 1.0 - eps)
    gamma = 1.0 / np.sqrt(1.0 - beta_squared)

    # beta . p and (gamma - 1) / beta^2
    beta_dot_p = np.sum(beta * p[..., 1:], axis=-1, keepdims=True)
    gamma_factor = np.where(beta_squared > 0.0, (gamma - 1.0) / np.maximum(beta_squared, 1e-300), 0.0)

    # boosted energy and momentum
    energy = gamma * (p[..., 0:1] - beta_dot_p)
    momentum = p[..., 1:] + (-gamma * p[..., 0:1] + gamma_factor * beta_dot_p) * beta
    return np.concatenate([energy, momentum], axis=-1)


# two unit vectors transverse to a direction
def frame(n):

    # polar and azimuthal angles of the direction
    cos_theta = np.clip(n[:, 2], -1.0, 1.0)
    sin_theta = np.sqrt(1.0 - cos_theta ** 2)
    phi = np.arctan2(n[:, 1], n[:, 0])

    # transverse unit vectors
    e1 = np.stack([cos_theta * np.cos(phi), cos_theta * np.sin(phi), -sin_theta], axis=-1)
    e2 = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)

    return e1, e2
