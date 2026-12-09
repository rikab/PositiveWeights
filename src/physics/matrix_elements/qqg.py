import os
import numpy as np
from constants import C_F, C_A, T_R, GAMMA_G
from soft_integral import interpolate_soft_table
from matrix_elements.qq import dilog


# soft integral table
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'data')
SOFT_TABLE = os.path.join(DATA_DIR, 'soft_table_qqg.npz')


# tree level q qbar g
def born_qqg(p, Q, alpha_s):

    # quark and antiquark energy fractions
    x1 = 2.0 * p[:, 0, 0] / Q
    x2 = 2.0 * p[:, 1, 0] / Q

    # matrix element in units of sigma0
    return 8.0 * np.pi * alpha_s * C_F / Q ** 2 * (x1 ** 2 + x2 ** 2) / ((1.0 - x1) * (1.0 - x2))


# R of the one loop q qbar g amplitude
def R(x, y):
    return np.log(x) * np.log(y) - np.log(x) * np.log(1.0 - x) - np.log(y) * np.log(1.0 - y) + np.pi ** 2 / 6.0 - dilog(x) - dilog(y)


# finite one loop function F(y12, y13, y23) of the q qbar g amplitude
def virtual_finite(y12, y13, y23):

    # rational part
    out = C_F * (y12 / (y12 + y13) + y12 / (y12 + y23) + (y12 + y23) / y13 + (y12 + y13) / y23)

    # single logs of the quark gluon invariants
    out = out + np.log(y13) * (C_F * (4.0 * y12 ** 2 + 2.0 * y12 * y13 + 4.0 * y12 * y23 + y13 * y23) / (y12 + y23) ** 2 + C_A * y13 / (y12 + y23))
    out = out + np.log(y23) * (C_F * (4.0 * y12 ** 2 + 2.0 * y12 * y23 + 4.0 * y12 * y13 + y13 * y23) / (y12 + y13) ** 2 + C_A * y23 / (y12 + y13))

    # color suppressed part
    bracket = (y12 ** 2 + (y12 + y13) ** 2) / (y13 * y23) * R(y12, y23) + (y12 ** 2 + (y12 + y23) ** 2) / (y13 * y23) * R(y12, y13)
    bracket = bracket + (y13 ** 2 + y23 ** 2) / (y13 * y23 * (y13 + y23)) - 2.0 * np.log(y12) * (y12 ** 2 / (y13 + y23) ** 2 + 2.0 * y12 / (y13 + y23))
    out = out - (2.0 * C_F - C_A) * bracket

    # gluon dipole part
    out = out - C_A * (y23 ** 2 + y13 ** 2 + 2.0 * y12) / (y13 * y23) * R(y13, y23)
    return out


# collinear and soft piece of the smeared constant for one leg
def leg_remainder(x, casimir, gamma_casimir):

    # collinear edge variables
    s = np.sqrt(x)
    a = (1.0 - s) / (1.0 + s)
    log2 = np.log(2.0)
    log_inverse = np.log(1.0 + 1.0 / s)
    log_plus = np.log(1.0 + s)

    # casimir part
    out = -8.0 * log2 * log_inverse + 4.0 * log_inverse ** 2 + 16.0 * log2 * log_plus - 8.0 * log_plus ** 2 - 4.0 * log2 ** 2 - 4.0 * dilog(a) - 4.0 * dilog(-a)

    # anomalous dimension part
    return casimir * out + 2.0 * gamma_casimir * (log_inverse - log2)


# soft dipole piece of the smeared constant for the pair ab with third parton c
def dipole_remainder(xa, xb, xc):

    ell = np.log((1.0 - xc) / (xa * xb))
    return -np.log(1.0 - xc) ** 2 - 2.0 * (np.log(xa) + np.log(xb)) * ell - ell ** 2 + 2.0 * dilog((1.0 - xa) * (1.0 - xb) / (xa * xb))


# closed form remainder of the constant
def remainder_qqg(x1, x2):

    x3 = 2.0 - x1 - x2

    # legs
    out = leg_remainder(x1, C_F, 1.5 * C_F) + leg_remainder(x2, C_F, 1.5 * C_F) + leg_remainder(x3, C_A, GAMMA_G)

    # dipoles weighted by minus T_i . T_j
    out = out - soft_color_sum(np.stack([dipole_remainder(x1, x2, x3), dipole_remainder(x1, x3, x2), dipole_remainder(x2, x3, x1)], axis=1))

    return out - C_F + 67.0 / 18.0 * C_A - 10.0 / 9.0 * T_R


# I12, I13, I23 weighted by T_i . T_j of the q qbar g Born
def soft_color_sum(integrals):
    return (0.5 * C_A - C_F) * integrals[:, 0] - 0.5 * C_A * (integrals[:, 1] + integrals[:, 2])


# leading power constant per event in units of alpha_s / 2 pi
def constant_qqg(p, Q):

    # quark and antiquark energy fractions
    x1 = 2.0 * p[:, 0, 0] / Q
    x2 = 2.0 * p[:, 1, 0] / Q

    # soft integrals at the Dalitz point (1 - x2, 1 - x1)
    soft = soft_color_sum(interpolate_soft_table(1.0 - x2, 1.0 - x1, SOFT_TABLE))

    return virtual_finite_over_born(x1, x2) + remainder_qqg(x1, x2) + soft


# finite one loop part over the Born at quark and antiquark energy fractions x1, x2
def virtual_finite_over_born(x1, x2):

    y12, y13, y23 = x1 + x2 - 1.0, 1.0 - x2, 1.0 - x1
    return virtual_finite(y12, y13, y23) * (1.0 - x1) * (1.0 - x2) / (x1 ** 2 + x2 ** 2)
