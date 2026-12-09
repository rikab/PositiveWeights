import os
import numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
import jax
import jax.numpy as jnp
from itertools import combinations
from kinematics import events_from_dalitz
jax.config.update("jax_enable_x64", True)


# 3 to 2 closed form
def semd_3_to_2(p, Q):

    # ascending energy fractions
    x = np.clip(np.sort(2.0 * p[:, :, 0] / Q, axis=1), 0.0, 1.0)
    x_i = x[:, 0]
    x_j = x[:, 1]
    x_k = x[:, 2]

    # three transport terms
    term_k = (1.0 - x_k) ** 2 * np.sqrt((1.0 - x_k) / (x_i * x_j))
    term_j = x_i * x_k * np.sqrt((1.0 - x_j) / (x_i * x_k))
    term_i = x_j * x_k * np.sqrt((1.0 - x_i) / (x_j * x_k))

    return Q ** 2 * np.clip(1.0 - term_k - term_j - term_i, 0.0, None)


# sorted peaks of one event, shape (n_partons, 4)
def event_spectral_function(p):

    # energies and directions
    energy = p[:, 0]
    direction = p[:, 1:] / energy[:, None]

    # pair angles and masses
    i_index, j_index = np.triu_indices(p.shape[0], k=1)
    cos_theta = jnp.sum(direction[i_index] * direction[j_index], axis=-1)
    omega = jnp.sqrt(jnp.clip(0.5 * (1.0 - cos_theta), 0.0, 1.0))
    mass = 2.0 * energy[i_index] * energy[j_index]

    # origin peak and sort
    omega = jnp.concatenate([jnp.zeros(1), omega])
    mass = jnp.concatenate([jnp.sum(energy ** 2)[None], mass])
    order = jnp.argsort(omega)

    return omega[order], mass[order]


# SEMD from sorted peaks
def semd_from_peaks(omega_p, mass_p, omega_q, mass_q):

    # cumulative masses
    upper_p = jnp.cumsum(mass_p)
    upper_q = jnp.cumsum(mass_q)
    lower_p = upper_p - mass_p
    lower_q = upper_q - mass_q

    # overlap and transport
    overlap = jnp.clip(jnp.minimum(upper_p[:, None], upper_q[None, :]) - jnp.maximum(lower_p[:, None], lower_q[None, :]), 0.0, None)
    self_p = jnp.sum(omega_p ** 2 * mass_p)
    self_q = jnp.sum(omega_q ** 2 * mass_q)
    cross = jnp.sum(omega_p[:, None] * omega_q[None, :] * overlap)

    return jnp.clip(self_p + self_q - 2.0 * cross, 0.0, None)


# smallest y_ij of a Dalitz point
DALITZ_FLOOR = 1e-9


# SEMD from four parton peaks to the Dalitz point (y12, y13, y23) = softmax(0, u1, u2)
def semd_at_log(omega_p, mass_p, u, Q):

    # Dalitz point kept off the edges
    y = jax.nn.softmax(jnp.concatenate([jnp.zeros(1), u]))
    y13 = jnp.clip(y[1], DALITZ_FLOOR, 1.0 - DALITZ_FLOOR)
    y23 = jnp.clip(y[2], DALITZ_FLOOR, 1.0 - y13 - DALITZ_FLOOR)

    # peaks of the three parton event and the transport
    omega_q, mass_q = event_spectral_function(events_from_dalitz(y13, y23, Q, backend=jnp))

    return semd_from_peaks(omega_p, mass_p, omega_q, mass_q), y13, y23


# lattice of starting points in the Dalitz triangle
def lattice_points(n_lattice):

    # cell centers of the unit square below the diagonal
    grid = (np.arange(n_lattice) + 0.5) / n_lattice
    a, b = np.meshgrid(grid, grid, indexing="ij")
    inside = a + b < 1.0

    return jnp.array(a[inside]), jnp.array(b[inside])


# Dalitz point of each pair merged in one four parton event
def merge_points(p, Q):

    # unmerged partons for each merged pair
    x = 2.0 * p[:, 0] / Q
    others = np.array([[k for k in range(p.shape[0]) if k not in pair] for pair in combinations(range(p.shape[0]), 2)])

    # y13 and y23 from the energy fractions of the two unmerged partons
    return 1.0 - x[others[:, 0]], 1.0 - x[others[:, 1]]


# 4 to 3 SEMD of one event
def semd_4_to_3_event(p, Q, lattice_y13, lattice_y23, n_keep, n_iterations):

    omega_p, mass_p = event_spectral_function(p)
    evaluate = jax.vmap(lambda u: semd_at_log(omega_p, mass_p, u, Q)[0])

    # starting points for the minimizer
    merge_y13, merge_y23 = merge_points(p, Q)
    y13 = jnp.clip(jnp.concatenate([lattice_y13, merge_y13]), DALITZ_FLOOR, 1.0 - DALITZ_FLOOR)
    y23 = jnp.clip(jnp.concatenate([lattice_y23, merge_y23]), DALITZ_FLOOR, 1.0 - y13 - DALITZ_FLOOR)
    y12 = jnp.clip(1.0 - y13 - y23, DALITZ_FLOOR, 1.0)
    starts = jnp.stack([jnp.log(y13 / y12), jnp.log(y23 / y12)], axis=-1)
    keep = jnp.argsort(evaluate(starts))[:n_keep]

    # initial simplex per start
    center = starts[keep]
    simplex = jnp.stack([center, center + jnp.array([0.3, 0.0]), center + jnp.array([0.0, 0.3])], axis=1)
    values = evaluate(simplex.reshape(-1, 2)).reshape(n_keep, 3)

    # one Nelder Mead step on every simplex
    def step(iteration, state):

        simplex, values = state
        order = jnp.argsort(values, axis=1)
        simplex = jnp.take_along_axis(simplex, order[..., None], axis=1)
        values = jnp.take_along_axis(values, order, axis=1)
        best, middle, worst = values[:, 0], values[:, 1], values[:, 2]
        centroid = 0.5 * (simplex[:, 0] + simplex[:, 1])
        direction = centroid - simplex[:, 2]

        # reflection, expansion, outside and inside contraction, shrink of the two worse vertices
        candidates = jnp.stack([centroid + direction, centroid + 2.0 * direction, centroid + 0.5 * direction, centroid - 0.5 * direction, 0.5 * (simplex[:, 0] + simplex[:, 1]), 0.5 * (simplex[:, 0] + simplex[:, 2])], axis=1)
        trial = evaluate(candidates.reshape(-1, 2)).reshape(n_keep, 6)
        reflect, expand, outside, inside = trial[:, 0], trial[:, 1], trial[:, 2], trial[:, 3]

        # Nelder Mead acceptance rules
        take_expand = (reflect < best) & (expand < reflect)
        take_reflect = (reflect < middle) & ~take_expand
        take_outside = (reflect >= middle) & (reflect < worst) & (outside <= reflect)
        take_inside = (reflect >= worst) & (inside < worst)
        shrink = ~(take_expand | take_reflect | take_outside | take_inside)
        choice = jnp.select([take_expand, take_reflect, take_outside, take_inside], [1, 0, 2, 3])
        new_point = jnp.take_along_axis(candidates, choice[:, None, None], axis=1)[:, 0]
        new_value = jnp.take_along_axis(trial, choice[:, None], axis=1)[:, 0]
        simplex = simplex.at[:, 2].set(jnp.where(shrink[:, None], candidates[:, 5], new_point))
        values = values.at[:, 2].set(jnp.where(shrink, trial[:, 5], new_value))
        simplex = simplex.at[:, 1].set(jnp.where(shrink[:, None], candidates[:, 4], simplex[:, 1]))
        values = values.at[:, 1].set(jnp.where(shrink, trial[:, 4], values[:, 1]))

        return simplex, values

    simplex, values = jax.lax.fori_loop(0, n_iterations, step, (simplex, values))

    # best vertex of the best start
    flat = jnp.argmin(values)
    value, y13, y23 = semd_at_log(omega_p, mass_p, simplex.reshape(-1, 2)[flat], Q)

    x = jnp.sort(jnp.stack([1.0 - y23, 1.0 - y13, y13 + y23]))

    return value, 1.0 - x[1], 1.0 - x[0]


# compiled minimizers by settings
compiled_minimizers = {}


# jitted and vmapped minimizer for one set of settings
def compiled_minimizer(Q, n_keep, n_iterations):

    key = (float(Q), n_keep, n_iterations)
    if key not in compiled_minimizers:
        compiled_minimizers[key] = jax.jit(jax.vmap(lambda event, lattice_y13, lattice_y23: semd_4_to_3_event(event, Q, lattice_y13, lattice_y23, n_keep, n_iterations), in_axes=(0, None, None)))
    return compiled_minimizers[key]


# 4 to 3 SEMD for an event array in batches
def semd_4_to_3(p, Q, n_lattice=20, n_keep=3, n_iterations=50, batch=5000, d=None):

    # 4 to 3 SEMD near one radius d
    if d is not None:
        return window_semd_4_to_3(p, Q, d, n_lattice, n_keep, n_iterations, batch)

    lattice_y13, lattice_y23 = lattice_points(n_lattice)
    run = compiled_minimizer(Q, n_keep, n_iterations)
    pieces = [run(jnp.asarray(p[start:start + batch]), lattice_y13, lattice_y23) for start in range(0, p.shape[0], batch)]

    return tuple(np.concatenate([np.asarray(piece[k]) for piece in pieces]) for k in range(3))


# 4 to 3 SEMD near one radius d
def window_semd_4_to_3(p, Q, d, n_lattice, n_keep, n_iterations, batch):

    # cheap search on every event
    value, y13, y23 = semd_4_to_3(p, Q, n_lattice=0, n_keep=1, n_iterations=25, batch=batch)

    # window events padded to whole batches
    window = np.flatnonzero((value >= d ** 2) & (value <= 4.0 * d ** 2))
    n_padded = int(np.ceil(len(window) / batch)) * batch
    padded = np.concatenate([window, np.repeat(window[:1], n_padded - len(window))])

    # full search values in the window
    if len(window) > 0:
        full = semd_4_to_3(p[padded], Q, n_lattice=n_lattice, n_keep=n_keep, n_iterations=n_iterations, batch=batch)
        value[window], y13[window], y23[window] = (piece[:len(window)] for piece in full)

    # cheap values outside the window
    return value, y13, y23


# batched spectral function and SEMD compiled once per event array shape
batched_spectral_function = jax.jit(jax.vmap(event_spectral_function))
batched_semd_one_target = jax.jit(jax.vmap(lambda p, omega_q, mass_q: semd_from_peaks(*event_spectral_function(p), omega_q, mass_q), in_axes=(0, None, None)))
batched_semd_pairs = jax.jit(jax.vmap(lambda p, q: semd_from_peaks(*event_spectral_function(p), *event_spectral_function(q))))


# sorted peaks of an event array
def spectral_function(p):

    omega, mass = batched_spectral_function(jnp.asarray(p))

    return np.asarray(omega), np.asarray(mass)


# SEMD between two event arrays or between an array and one event
def semd(p, q):

    # one target event shared by all events
    if q.shape[0] == 1 and p.shape[0] != 1:
        omega_q, mass_q = event_spectral_function(jnp.asarray(q[0]))
        return np.asarray(batched_semd_one_target(jnp.asarray(p), omega_q, mass_q))

    # event by event pairs
    return np.asarray(batched_semd_pairs(jnp.asarray(p), jnp.asarray(q)))
