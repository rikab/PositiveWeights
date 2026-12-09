import numpy as np
from kinematics import smallest_invariant, pairwise_invariants, boost, frame
from phase_space.RAMBO import rambo_sampler, rambo_volume
from phase_space.dalitz_sampler import dalitz_sampler


# daughters, spectator, untouched parton, and roles of each channel
emission_channels = [(0, 2, 1, 3, (0, 1, 2)), (0, 3, 1, 2, (0, 1, 2)), (1, 2, 0, 3, (1, 0, 2)), (1, 3, 0, 2, (1, 0, 2)), (2, 3, 0, 1, (2, 0, 1))]


# Catani Seymour splitting of an emitter against a spectator
def emit(emitter, spectator, y, z, phi):

    # pair rest frame and emitter direction
    total = emitter + spectator
    beta = total[:, 1:] / total[:, :1]
    emitter_cm = boost(emitter, beta)
    spectator_cm = boost(spectator, beta)
    root_s = 2.0 * emitter_cm[:, 0]
    n = emitter_cm[:, 1:] / emitter_cm[:, :1]
    e1, e2 = frame(n)

    # transverse momentum of the splitting
    transverse = np.zeros_like(emitter_cm)
    transverse[:, 1:] = (np.sqrt(z * (1.0 - z) * y) * root_s)[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)

    # daughters and recoiling spectator
    daughter_i = z[:, None] * emitter_cm + (y * (1.0 - z))[:, None] * spectator_cm + transverse
    daughter_j = (1.0 - z)[:, None] * emitter_cm + (y * z)[:, None] * spectator_cm - transverse
    recoiled = (1.0 - y)[:, None] * spectator_cm

    return boost(daughter_i, -beta), boost(daughter_j, -beta), boost(recoiled, -beta)


# events from one emission channel
def sample_emission_channel(channel, n_events, Q, rng, y_min, y_min_reduced):

    # reduced three parton point with emitter, spectator, and untouched parton
    i, j, k, l, roles = channel
    reduced, weight_3 = dalitz_sampler(n_events, Q, rng, y_min_reduced, 'log')
    emitter, spectator, untouched = reduced[:, roles[0]], reduced[:, roles[1]], reduced[:, roles[2]]

    # splitting variables
    y = y_min * np.exp(rng.uniform(size=n_events) * np.log(1.0 / y_min))
    z = rng.uniform(size=n_events)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_events)

    # four parton event in the channel slots
    physical = weight_3 > 0.0
    p = np.zeros((n_events, 4, 4))
    p[physical, i], p[physical, j], p[physical, k] = emit(emitter[physical], spectator[physical], y[physical], z[physical], phi[physical])
    p[:, l] = untouched

    return p, physical


# density of one emission channel per unit four body phase space
def emission_density(channel, p, Q, y_min, y_min_reduced):

    # Catani Seymour variables and the reduced momenta
    i, j, k, l, roles = channel
    s = pairwise_invariants(p)
    s_ijk = s[:, i, j] + s[:, i, k] + s[:, j, k]
    y = s[:, i, j] / s_ijk
    merged = p[:, i] + p[:, j] - (y / (1.0 - y))[:, None] * p[:, k]
    recoiled = p[:, k] / (1.0 - y)[:, None]
    by_position = [merged, recoiled, p[:, l]]
    reduced = np.stack([by_position[roles.index(role)] for role in (0, 1, 2)], axis=1)

    # reduced Dalitz invariants and the channel density
    y_reduced = pairwise_invariants(reduced) / Q ** 2
    y12, y13, y23 = y_reduced[:, 0, 1], y_reduced[:, 0, 2], y_reduced[:, 1, 2]
    log_range = np.log(1.0 / y_min)
    log_range_reduced = np.log(1.0 / y_min_reduced)
    inside = (y12 > y_min_reduced) & (y13 > y_min_reduced) & (y23 > y_min_reduced) & (y >= y_min) & (y < 1.0)
    density_3 = 16.0 * np.pi ** 2 / (Q ** 2 * y13 * y23 * log_range_reduced ** 2)
    density_emission = 16.0 * np.pi ** 2 / (s_ijk * y * (1.0 - y) * log_range)

    return np.where(inside, density_3 * density_emission, 0.0)


# mixture of the emission channels and flat phase space
def emission_sampler(n_events, Q, rng, y_min, y_min_reduced, flat_share=0.1):

    # each event from one channel or from flat phase space
    n_channels = len(emission_channels)
    choice = np.where(rng.uniform(size=n_events) < flat_share, n_channels, rng.integers(n_channels, size=n_events))
    p = np.empty((n_events, 4, 4))
    physical = np.ones(n_events, dtype=bool)
    for index, channel in enumerate(emission_channels):
        chosen = choice == index
        p[chosen], physical[chosen] = sample_emission_channel(channel, np.sum(chosen), Q, rng, y_min, y_min_reduced)
    flat = (choice == n_channels) | ~physical
    p[flat] = rambo_sampler(np.sum(flat), 4, Q, rng)[0]

    # inverse mixture density as the weight of physical draws above the cut
    density = (1.0 - flat_share) * np.mean([emission_density(channel, p, Q, y_min, y_min_reduced) for channel in emission_channels], axis=0) + flat_share / rambo_volume(4, Q)
    smallest = smallest_invariant(p, Q)
    weight = np.where(physical & (smallest > y_min * Q ** 2), 1.0 / density, 0.0)

    return p, weight


# four parton events from the flat or emission sampler
def four_parton_sampler(n_events, Q, rng, y_min=0.0, sampler='flat', y_min_reduced=None):

    if sampler == 'flat':

        return rambo_sampler(n_events, 4, Q, rng, y_min)

    if sampler == 'emission':

        return emission_sampler(n_events, Q, rng, y_min, y_min if y_min_reduced is None else y_min_reduced)

    # unknown mode
    raise ValueError(f'unknown sampler {sampler}')
