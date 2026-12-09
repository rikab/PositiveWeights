import numpy as np
from kinematics import events_from_dalitz


# Dalitz triangle sampler
def dalitz_sampler(n_events, Q, rng, y_min=0.0, sampler='flat'):

    # allowed modes and cut
    if sampler not in ('flat', 'log'):
        raise ValueError(f'unknown sampler {sampler}')
    if sampler == 'log' and y_min <= 0.0:
        raise ValueError('log sampler needs y_min > 0')

    if sampler == 'flat':

        # uniform points in y13 + y23 < 1
        u = rng.uniform(size=(n_events, 2))
        flip = np.sum(u, axis=1) > 1.0
        u[flip] = 1.0 - u[flip]
        y13 = u[:, 0]
        y23 = u[:, 1]

        # phase space volume over sampling density
        weight = np.full(n_events, Q ** 2 / (32.0 * np.pi ** 2))

    else:

        # uniform in log y above y_min
        log_range = np.log(1.0 / y_min)
        u = rng.uniform(size=(n_events, 2)) * log_range
        y13 = y_min * np.exp(u[:, 0])
        y23 = y_min * np.exp(u[:, 1])

        # jacobian y13 y23 times the log square
        weight = Q ** 2 / (16.0 * np.pi ** 2) * y13 * y23 * log_range ** 2

    # momenta
    y12 = 1.0 - y13 - y23
    p = events_from_dalitz(y13, y23, Q)

    # invariant cut
    inside = (y12 > y_min) & (y13 > y_min) & (y23 > y_min)
    weight = np.where(inside, weight, 0.0)

    return p, weight
