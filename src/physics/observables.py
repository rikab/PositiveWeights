import ctypes
import functools
import os
import numpy as np
from constants import C_F
from kinematics import dot, pairwise_invariants


# thrust, thrust axis, and hemisphere of each parton
def thrust_hemispheres(p):

    # every subset of partons with the last one always on the other side
    n_partons = p.shape[1]
    momentum = p[:, :, 1:]
    subsets = np.right_shift(np.arange(1, 2 ** (n_partons - 1))[:, None], np.arange(n_partons)) % 2 == 1

    # subset with the largest summed momentum
    total = np.einsum('mk,eki->emi', subsets.astype(float), momentum)
    length = np.sqrt(np.sum(total ** 2, axis=2))
    best = np.argmax(length, axis=1)
    rows = np.arange(len(p))

    # tau, thrust axis, and hemisphere from the longest sum
    momentum_sum = np.sum(np.sqrt(np.sum(momentum ** 2, axis=2)), axis=1)
    axis = total[rows, best] / np.maximum(length[rows, best], 1e-300)[:, None]
    return 1.0 - 2.0 * length[rows, best] / momentum_sum, axis, subsets[best]


# thrust tau = 1 - T
def thrust(p, Q, hemispheres=None):

    # thrust search if hemispheres is None
    if hemispheres is None:
        hemispheres = thrust_hemispheres(p)

    return hemispheres[0]


# thrust spectrum at order alpha_s in units of sigma0
def thrust_lo_analytic(tau, alpha_s):

    # ERT coefficient function
    log_term = 2.0 * (3.0 * tau ** 2 - 3.0 * tau + 2.0) / (tau * (1.0 - tau)) * np.log((1.0 - 2.0 * tau) / tau)
    rational_term = 3.0 * (1.0 - 3.0 * tau) * (1.0 + tau) / tau

    return alpha_s * C_F / (2.0 * np.pi) * (log_term - rational_term)


# heavy jet mass rho_H as the larger hemisphere mass squared over Q^2
def heavy_jet_mass(p, Q, hemispheres=None):

    # thrust search if hemispheres is None
    if hemispheres is None:
        hemispheres = thrust_hemispheres(p)
    side = hemispheres[2]

    # squared mass of each hemisphere
    masses = [np.maximum(dot(hemisphere, hemisphere), 0.0) for hemisphere in (np.sum(p * side[:, :, None], axis=1), np.sum(p * ~side[:, :, None], axis=1))]

    return np.maximum(masses[0], masses[1]) / Q ** 2


# broadening of each thrust hemisphere
def hemisphere_broadenings(p, hemispheres):

    # transverse momentum of each parton to the thrust axis
    tau, axis, side = hemispheres
    momentum = p[:, :, 1:]
    magnitude = np.sqrt(np.sum(momentum ** 2, axis=2))
    projection = np.sum(momentum * axis[:, None, :], axis=2)
    transverse = np.sqrt(np.maximum(magnitude ** 2 - projection ** 2, 0.0))

    # hemisphere sums over twice the summed momenta
    momentum_sum = np.sum(magnitude, axis=1)
    return np.stack([np.sum(transverse * side, axis=1), np.sum(transverse * ~side, axis=1)], axis=1) / (2.0 * momentum_sum[:, None])


# total broadening B_T
def total_broadening(p, Q, hemispheres=None):

    # thrust search if hemispheres is None
    if hemispheres is None:
        hemispheres = thrust_hemispheres(p)

    return hemisphere_broadenings(p, hemispheres).sum(axis=1)


# wide broadening B_W
def wide_broadening(p, Q, hemispheres=None):

    # thrust search if hemispheres is None
    if hemispheres is None:
        hemispheres = thrust_hemispheres(p)

    return hemisphere_broadenings(p, hemispheres).max(axis=1)


# C-parameter 3 - 3 sum (p_i.p_j)^2 / (E_i E_j Q^2)
def c_parameter(p, Q):

    # sum over parton pairs with s_ij = 2 p_i.p_j
    i_index, j_index = np.triu_indices(p.shape[1], k=1)
    s = pairwise_invariants(p)
    energy = p[:, :, 0]

    return 3.0 - 0.75 * np.sum(s[:, i_index, j_index] ** 2 / (energy[:, i_index] * energy[:, j_index]), axis=1) / Q ** 2


# JADE y3 with E-scheme merging of the closest pair
def jade_y3(p, Q):

    # y of every parton pair
    n_partons = p.shape[1]
    i_index, j_index = np.triu_indices(n_partons, k=1)
    y = pairwise_invariants(p)[:, i_index, j_index] / Q ** 2
    if n_partons == 3:
        return y.min(axis=1)

    # merge the closest pair and keep the other two
    closest = np.argmin(y, axis=1)
    rows = np.arange(len(p))
    others = np.array([[m for m in range(n_partons) if m not in pair] for pair in zip(i_index, j_index)])
    jets = np.stack([p[rows, i_index[closest]] + p[rows, j_index[closest]], p[rows, others[closest, 0]], p[rows, others[closest, 1]]], axis=1)

    # smallest y among the three jets
    return np.min(pairwise_invariants(jets)[:, [0, 0, 1], [1, 2, 2]], axis=1) / Q ** 2


# event-wide Les Houches angularity
def angularity(p, Q, hemispheres=None):

    # thrust search if hemispheres is None
    if hemispheres is None:
        hemispheres = thrust_hemispheres(p)
    axis = hemispheres[1]

    # angle to the thrust axis folded into [0, pi/2]
    momentum = p[:, :, 1:]
    folded_angle = np.arctan2(np.linalg.norm(np.cross(momentum, axis[:, None, :]), axis=2), np.abs(np.sum(momentum * axis[:, None, :], axis=2)))

    # sum of E_i / Q (theta_i / (pi / 2))^(1/2)
    return np.sum(p[:, :, 0] / Q * np.sqrt(folded_angle / (np.pi / 2)), axis=1)


# EEC as cos chi and weight 2 E_i E_j / Q^2 of every parton pair
def eec(p, Q):

    # pairs i < j
    i_index, j_index = np.triu_indices(p.shape[1], k=1)
    momentum = p[:, :, 1:]
    squared = np.sum(momentum ** 2, axis=2)

    # cosine and weight of each pair
    cosines = np.sum(momentum[:, i_index] * momentum[:, j_index], axis=2) / np.sqrt(squared[:, i_index] * squared[:, j_index])
    weights = 2.0 * p[:, i_index, 0] * p[:, j_index, 0] / Q ** 2

    return cosines, weights


# isotropy solver library path and availability
ISOTROPY_LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'isotropy_solver.so')
ISOTROPY_AVAILABLE = os.path.exists(ISOTROPY_LIBRARY)
if not ISOTROPY_AVAILABLE:
    print("isotropy skipped: build it with bash src/physics/build_isotropy.sh")


# compiled isotropy solver on first use
@functools.lru_cache(maxsize=None)
def isotropy_solver():

    # library and argument types
    library = ctypes.CDLL(ISOTROPY_LIBRARY)
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    library.isotropy_batch.argtypes = [pointer, ctypes.c_long, ctypes.c_int, pointer, pointer, ctypes.c_int, pointer, pointer, integers]
    library.isotropy_threads.argtypes = [ctypes.c_int]

    return library


# transport value W, area mismatch, and Newton steps of each event
def isotropy_transport(p, threads=16, nodes=16):

    # the C arrays hold at most four partons
    if p.shape[1] > 4:
        raise ValueError('at most 4 partons')

    # Gauss Legendre rule on [0, 1]
    unit_nodes, unit_weights = np.polynomial.legendre.leggauss(nodes)
    unit_nodes = np.ascontiguousarray(0.5 * (unit_nodes + 1))
    unit_weights = np.ascontiguousarray(0.5 * unit_weights)

    # outputs and the call
    p = np.ascontiguousarray(p, dtype=np.float64)
    values = np.zeros(len(p))
    residuals = np.zeros(len(p))
    iterations = np.zeros(len(p), dtype=np.int32)
    library = isotropy_solver()
    library.isotropy_threads(threads)
    library.isotropy_batch(p, len(p), p.shape[1], unit_nodes, unit_weights, nodes, values, residuals, iterations)

    return values, residuals, iterations


# isotropy observable 1 - W
def isotropy(p, Q, threads=16):

    return 1.0 - isotropy_transport(p, threads)[0]
