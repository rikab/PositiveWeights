import os
import time
import numpy as np
from kinematics import boost, events_from_dalitz
from semd import semd_4_to_3


# unit vectors about parton i at polar variable z and azimuth phi from partner j
def soft_directions(p, i, j, z, phi):

    # transverse frame about parton i with e1 toward j
    direction = p[:, :, 1:] / p[:, :, 0:1]
    axis = direction[:, i]
    e1 = direction[:, j] - np.sum(direction[:, j] * axis, axis=-1, keepdims=True) * axis
    reference = np.where(np.abs(axis[:, 0:1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = np.where(np.linalg.norm(e1, axis=-1, keepdims=True) < 1e-12, np.cross(axis, reference), e1)
    e1 = e1 / np.linalg.norm(e1, axis=-1, keepdims=True)
    e2 = np.cross(axis, e1)

    # polar and azimuthal parts
    cos_theta = (1.0 - 2.0 * z)[..., None]
    sin_theta = (2.0 * np.sqrt(z * (1.0 - z)))[..., None]

    return cos_theta * axis[:, None, :] + sin_theta * (np.cos(phi)[..., None] * e1[:, None, :] + np.sin(phi)[..., None] * e2[:, None, :])


# one event per direction n_s with a soft gluon of energy e_s Q
def soft_events(p, n_s, e_s, Q):

    n_events, n_directions = n_s.shape[:2]

    # hard system scaled to the reduced mass and boosted against the soft gluon
    hard = np.repeat(p * np.sqrt(1.0 - 2.0 * e_s), n_directions, axis=0)
    beta = (e_s / (1.0 - e_s)) * n_s.reshape(-1, 3)
    hard = boost(hard, beta[:, None, :])

    # soft gluon momentum along n_s
    soft = e_s * Q * np.concatenate([np.ones((n_events * n_directions, 1, 1)), n_s.reshape(-1, 1, 3)], axis=-1)

    return np.concatenate([hard, soft], axis=1)


# sum_k 2 E_k Omega_ks from the 4 to 3 SEMD at soft energy e_s Q
def soft_sum_semd(p, n_s, Q, e_s=1e-3):

    n_events, n_directions = n_s.shape[:2]
    value = semd_4_to_3(soft_events(p, n_s, e_s, Q), Q)[0]

    # floor at the float64 noise of the distance formula
    value = np.clip(np.asarray(value), 1e-12 * Q ** 2, None)

    return value.reshape(n_events, n_directions) / (e_s * Q)


# Gauss Legendre nodes about parton i in log z and phi with a tail node at z_min
def soft_nodes(p, i, n_z, n_phi, z_min, n_sub):

    # integration intervals in log z
    n_events = p.shape[0]
    direction = p[:, :, 1:] / p[:, :, 0:1]
    crossing = 0.5 * (1.0 - np.sum(direction * direction[:, i:i + 1], axis=-1))
    crossing = np.sort(np.clip(np.delete(crossing, i, axis=1), z_min, 1.0), axis=1)
    edges = np.log(np.concatenate([np.full((n_events, 1), z_min), crossing, np.ones((n_events, 1))], axis=1))

    # each panel split in log z into n_sub pieces graded toward both ends
    fraction = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_sub) / n_sub))
    edges = np.concatenate([(edges[:, :-1, None] + (edges[:, 1:] - edges[:, :-1])[:, :, None] * fraction).reshape(n_events, -1), edges[:, -1:]], axis=1)

    # log z nodes and weights on every panel plus the tail node
    nodes, weights = np.polynomial.legendre.leggauss(n_z)
    center = 0.5 * (edges[:, 1:] + edges[:, :-1])
    half = 0.5 * (edges[:, 1:] - edges[:, :-1])
    log_z = np.concatenate([(center[:, :, None] + half[:, :, None] * nodes).reshape(n_events, -1), np.full((n_events, 1), np.log(z_min))], axis=1)
    weight_z = np.concatenate([(half[:, :, None] * weights).reshape(n_events, -1), np.ones((n_events, 1))], axis=1)

    # phi nodes on [0, 2 pi]
    nodes_phi, weights_phi = np.polynomial.legendre.leggauss(n_phi)
    phi = np.pi * (1.0 + nodes_phi)
    weight_phi = np.pi * weights_phi

    # outer product flattened to directions
    z = np.repeat(np.exp(log_z), n_phi, axis=1)
    phi = np.tile(phi, log_z.shape[1])[None, :] * np.ones((n_events, 1))
    weight = np.repeat(weight_z, n_phi, axis=1) * np.tile(weight_phi, log_z.shape[1])

    return z, phi, weight


# residual soft integrand for the half eikonal along parton i per unit solid angle
def soft_half_integrand(p, i, j, n_s, soft_sum_value):

    energy = p[:, :, 0]
    direction = p[:, :, 1:] / energy[:, :, None]

    # kernel from the dot products
    n_ij = 1.0 - np.sum(direction[:, i] * direction[:, j], axis=-1)[:, None]
    n_is = 1.0 - np.einsum('na,nsa->ns', direction[:, i], n_s)
    n_js = 1.0 - np.einsum('na,nsa->ns', direction[:, j], n_s)
    kernel = (n_ij + n_js - n_is) / (2.0 * n_js)

    # log of the soft SEMD over the collinear limit toward i
    log_term = np.log(soft_sum_value / (n_is * energy[:, i:i + 1]))

    # collinear subtraction from the transverse projections about i
    axis = direction[:, i]
    transverse_k = direction - np.sum(direction * axis[:, None, :], axis=-1, keepdims=True) * axis[:, None, :]
    transverse_s = n_s - np.sum(n_s * axis[:, None, :], axis=-1, keepdims=True) * axis[:, None, :]
    cos_half_squared = 0.5 * (1.0 + np.sum(direction * axis[:, None, :], axis=-1))
    cos_squared = np.einsum('nka,nsa->nsk', transverse_k, transverse_s) ** 2 / np.clip(np.sum(transverse_k ** 2, axis=-1)[:, None, :] * np.sum(transverse_s ** 2, axis=-1)[:, :, None], 1e-300, None)
    weight_k = energy * cos_half_squared / energy[:, i:i + 1]
    weight_k[:, i] = 0.0
    subtraction = np.log(1.0 + np.sum(weight_k[:, None, :] * cos_squared, axis=-1))

    return (kernel * log_term - subtraction) / n_is


# partition of unity piece for parton k on the sphere
def partition(p, n_s, k):

    direction = p[:, :, 1:] / p[:, :, 0:1]
    inverse = 1.0 / np.clip(1.0 - np.einsum('nka,nsa->nsk', direction, n_s), 1e-300, None)

    return inverse[:, :, k] / np.sum(inverse, axis=-1)


# residual soft integrals I^(ij) / pi for all pairs with node sets about every parton
def soft_integrals(p, Q, soft_sum, n_z=8, n_phi=32, z_min=1e-6, n_sub=32):

    n_events, n_partons = p.shape[:2]
    out = np.zeros((n_events, n_partons, n_partons))

    for k in range(n_partons):

        # quadrature about parton k
        z, phi, weight = soft_nodes(p, k, n_z, n_phi, z_min, n_sub)
        n_s = soft_directions(p, k, (k + 1) % n_partons, z, phi)
        weight = np.where(weight > 0.0, 2.0 * z * weight * partition(p, n_s, k), 0.0)
        soft_sum_value = soft_sum(p, n_s, Q)

        # every ordered pair on the same directions
        for i in range(n_partons):
            for j in range(n_partons):
                if i != j:
                    out[:, i, j] = out[:, i, j] + np.sum(np.where(weight > 0.0, weight * soft_half_integrand(p, i, j, n_s, soft_sum_value), 0.0), axis=1)

    return (out + np.swapaxes(out, 1, 2)) / np.pi


# I12, I13, I23 over pi at three parton Dalitz points from the 4 to 3 minimizer
def soft_integrals_dalitz(y13, y23, Q, e_s=1e-5):

    p = events_from_dalitz(np.atleast_1d(y13), np.atleast_1d(y23), Q)
    soft_sum = lambda p, n_s, Q: soft_sum_semd(p, n_s, Q, e_s)
    out = soft_integrals(p, Q, soft_sum)

    return np.stack([out[:, 0, 1], out[:, 0, 2], out[:, 1, 2]], axis=1)


# soft integral table on a log grid in (y13, y23) saved after every chunk
def soft_table(path, Q, n_grid=10, y_min=1e-4, e_s=1e-5, chunk=4, diagonal_offset=0.03):

    # new grid with entries copied from the finished and partial tables
    log_grid = np.linspace(np.log(y_min), 0.0, n_grid)
    values = np.full((n_grid, n_grid, 3), np.nan)
    partial_path = path.replace('.npz', '_partial.npz')
    for source in (path, partial_path):
        try:
            old = np.load(source)
        except FileNotFoundError:
            continue
        match = np.abs(log_grid[:, None] - old['log_grid'][None, :]) < 1e-9
        new_index, old_index = np.nonzero(match)
        copied = old['values'][np.ix_(old_index, old_index)]
        values[np.ix_(new_index, new_index)] = np.where(np.isnan(copied), values[np.ix_(new_index, new_index)], copied)

    # missing points inside the triangle with y13 <= y23
    y13, y23 = np.meshgrid(np.exp(log_grid), np.exp(log_grid), indexing='ij')
    rows, cols = np.nonzero((y13 + y23 < 1.0 - 1e-6) & (y13 <= y23) & np.isnan(values[:, :, 0]))

    # fill the table in chunks
    start = time.time()
    for first in range(0, len(rows), chunk):
        chunk_rows = rows[first:first + chunk]
        chunk_cols = cols[first:first + chunk]
        out = soft_integrals_dalitz(y13[chunk_rows, chunk_cols] * np.where(chunk_rows == chunk_cols, 1.0 + diagonal_offset, 1.0), y23[chunk_rows, chunk_cols], Q, e_s)
        values[chunk_rows, chunk_cols] = out
        values[chunk_cols, chunk_rows] = out[:, [0, 2, 1]]
        np.savez(partial_path, log_grid=log_grid, values=values, Q=Q, e_s=e_s)
        print(first + len(chunk_rows), 'of', len(rows), 'points', round((time.time() - start) / 60.0, 1), 'minutes', flush=True)

    # save the complete table and remove the partial file
    np.savez(path, log_grid=log_grid, values=values, Q=Q, e_s=e_s)
    if os.path.exists(partial_path):
        os.remove(partial_path)

    return log_grid, values


# loaded tables by path
soft_tables = {}


# bilinear interpolation in (log y13, log y23) without corners outside the triangle
def interpolate_dalitz(y13, y23, log_grid, values):

    # cell and fractional position clipped to the grid
    step = log_grid[1] - log_grid[0]
    y13 = np.where(y13 > 0.0, y13, np.exp(log_grid[0]))
    y23 = np.where(y23 > 0.0, y23, np.exp(log_grid[0]))
    position13 = np.clip((np.log(y13) - log_grid[0]) / step, 0.0, len(log_grid) - 1.000001)
    position23 = np.clip((np.log(y23) - log_grid[0]) / step, 0.0, len(log_grid) - 1.000001)
    cell13 = position13.astype(int)
    cell23 = position23.astype(int)
    fraction13 = position13 - cell13
    fraction23 = position23 - cell23

    # corner weights renormalized without NaN corners
    corner = np.stack([values[cell13, cell23], values[cell13 + 1, cell23], values[cell13, cell23 + 1], values[cell13 + 1, cell23 + 1]], axis=1)
    weight = np.stack([(1.0 - fraction13) * (1.0 - fraction23), fraction13 * (1.0 - fraction23), (1.0 - fraction13) * fraction23, fraction13 * fraction23], axis=1)
    weight = np.where(np.isnan(corner.reshape(corner.shape[0], 4, -1)[:, :, 0]), 0.0, weight)
    weight = weight / np.sum(weight, axis=1, keepdims=True)
    weight = weight.reshape(weight.shape + (1,) * (corner.ndim - 2))

    return np.sum(weight * np.nan_to_num(corner), axis=1)


# table loaded once per path
def cached_table(path):

    if path not in soft_tables:
        soft_tables[path] = np.load(path)

    return soft_tables[path]


# soft table at Dalitz points
def interpolate_soft_table(y13, y23, path):

    table = cached_table(path)

    return interpolate_dalitz(y13, y23, table['log_grid'], table['values'])
