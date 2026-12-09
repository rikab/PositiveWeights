import numpy as np
from math import factorial
from kinematics import smallest_invariant, boost, dot


# massless n-body volume over the two-body volume
def rambo_volume(n_partons, Q):

    return 8 * np.pi * (2 * np.pi) ** (4 - 3 * n_partons) * (np.pi / 2) ** (n_partons - 1) * Q ** (2 * n_partons - 4) / (factorial(n_partons - 1) * factorial(n_partons - 2))


# RAMBO flat sampler of Kleiss et al. 1986
def rambo_sampler(n_events, n_partons, Q, rng, y_min=0.0):

    # isotropic massless momenta with exponential energies
    random = rng.uniform(size=(4, n_events, n_partons))
    cosine = 2 * random[0] - 1
    phi = 2 * np.pi * random[1]
    energy = -np.log(random[2] * random[3])
    transverse = energy * np.sqrt(1 - cosine ** 2)
    isotropic = np.stack([energy, transverse * np.cos(phi), transverse * np.sin(phi), energy * cosine], axis=-1)

    # boost and scale taking the total momentum to (Q, 0)
    total = np.sum(isotropic, axis=1)
    mass = np.sqrt(dot(total, total))
    momenta = (Q / mass)[:, None, None] * boost(isotropic, total[:, None, 1:] / total[:, None, :1])

    # phase space volume for events passing the invariant cut on every pair
    weight = np.where(smallest_invariant(momenta, Q) > y_min * Q ** 2, rambo_volume(n_partons, Q), 0.0)

    return momenta, weight
