import numpy as np
from constants import C_F, C_A, GAMMA_G, casimir, color_dot_products
from kinematics import frame, pairwise_invariants


# invariant factor V_k of the azimuthal integration per parton
def collinear_azimuthal_amplitude(p, Q):

    # energies and directions
    energy = p[:, :, 0]
    direction = p[:, :, 1:] / energy[:, :, None]
    n_events, n_partons = energy.shape

    # transverse basis about parton k
    e1, e2 = frame(direction.reshape(-1, 3))
    e1 = e1.reshape(n_events, n_partons, 3)
    e2 = e2.reshape(n_events, n_partons, 3)

    # half angle cosines and azimuths of parton i about parton k
    cos_theta = np.einsum('nka,nia->nki', direction, direction)
    cos_half_squared = 0.5 * (1.0 + cos_theta)
    phi = np.arctan2(np.einsum('nka,nia->nki', e2, direction), np.einsum('nka,nia->nki', e1, direction))

    # E_i cos^2(theta_ik / 2) with i = k removed
    weight = energy[:, None, :] * cos_half_squared * (1.0 - np.eye(n_partons))

    # double sum over the other partons
    sin_squared = np.sin(phi[:, :, :, None] - phi[:, :, None, :]) ** 2
    double_sum = np.sum(weight[:, :, :, None] * weight[:, :, None, :] * sin_squared, axis=(2, 3))

    # V_k of parton k
    radicand = (0.5 * (Q - 2.0 * energy)) ** 2 - 2.0 * double_sum
    return np.sqrt(np.clip(radicand, 0.0, None)) / (2.0 * energy)


# coefficients c2 and c1 of L^2 and L in the one emission smearing
def log_coefficients(p, Q, flavors):

    # flavor content
    energy = p[:, :, 0]
    n_events = p.shape[0]
    n_quarks = sum(1 for flavor in flavors if flavor != 'g')
    n_gluons = len(flavors) - n_quarks
    casimirs = casimir(flavors)
    color_products = color_dot_products(flavors)

    # double log
    coefficient_2 = np.full(n_events, -(n_quarks * C_F + n_gluons * C_A))

    # single log from the collinear anomalous dimensions
    coefficient_1 = np.full(n_events, n_quarks * 1.5 * C_F + n_gluons * GAMMA_G)

    # single log from the soft dipoles
    off_diagonal = ~np.eye(len(flavors), dtype=bool)
    coefficient_1 = coefficient_1 + 2.0 * np.sum(color_products[off_diagonal] * np.log(pairwise_invariants(p)[:, off_diagonal] / Q ** 2), axis=1)

    # b_i of the collinear splittings
    amplitude = collinear_azimuthal_amplitude(p, Q)
    base = (Q + 2.0 * energy) / (4.0 * energy)
    b = 0.5 * (np.sqrt(base + amplitude) + np.sqrt(np.clip(base - amplitude, 0.0, None)))

    # single log from the collinear splittings
    coefficient_1 = coefficient_1 - 4.0 * np.sum(casimirs * np.log(b), axis=1)

    return coefficient_2, coefficient_1


# smeared matrix element with one unresolved emission over the born
def smeared_one_emission(p, Q, flavors, d, alpha_s, constant=None):

    # c2 L^2 + c1 L + c0 at radius d
    big_l = np.log(Q ** 2 / (2.0 * d ** 2))
    coefficient_2, coefficient_1 = log_coefficients(p, Q, flavors)
    coefficient_0 = 0.0 if constant is None else constant
    return 1.0 + alpha_s / (2.0 * np.pi) * (coefficient_2 * big_l ** 2 + coefficient_1 * big_l + coefficient_0)


# radius of the zero of the one emission smearing
def critical_radius(p, Q, flavors, alpha_s, constant=None):

    # quadratic c2 L^2 + c1 L + c0 = 0
    a = alpha_s / (2.0 * np.pi)
    coefficient_2, coefficient_1 = log_coefficients(p, Q, flavors)
    coefficient_0 = 1.0 / a + (0.0 if constant is None else constant)

    # root with L > 0
    big_l = (-coefficient_1 - np.sqrt(coefficient_1 ** 2 - 4.0 * coefficient_2 * coefficient_0)) / (2.0 * coefficient_2)

    return Q * np.sqrt(0.5 * np.exp(-big_l))
