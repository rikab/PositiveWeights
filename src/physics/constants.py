import numpy as np


PI = np.pi
TWOPI = 2.0 * PI

ZETA3 = 1.2020569031595942
ZETA5 = 1.0369277551433699

ALPHA = 1.0 / 137.035999084
ALPHA_S_DEFAULT = 0.118

M_Z = 91.1876

N_C = 3.0
C_F = (N_C**2 - 1.0) / (2.0 * N_C)
C_A = N_C
N_F = 5

# ERT convention T_R = n_f T_F
T_F = 0.5
T_R = N_F * T_F

# gluon collinear coefficient
GAMMA_G = 11.0 / 6.0 * C_A - 2.0 / 3.0 * T_R

QUARK_PDG = np.array([1, 2, 3, 4, 5])
QUARK_CHARGE = np.array([-1.0/3.0, 2.0/3.0, -1.0/3.0, 2.0/3.0, -1.0/3.0])
SUM_EQ2 = float(np.sum(QUARK_CHARGE**2))


# Born e+e- -> hadrons total cross section in GeV^-2
def born_cross_section(Q):

    return 4.0 * np.pi * ALPHA**2 / (3.0 * Q**2) * N_C * SUM_EQ2


# casimir per flavor label
def casimir(flavors):

    return np.array([C_A if flavor == 'g' else C_F for flavor in flavors])


# T_i . T_j for 2 and 3 partons
def color_dot_products(flavors):

    # casimirs
    c = casimir(flavors)
    n = len(flavors)
    t = np.zeros((n, n))

    # two partons
    if n == 2:
        t[0, 1] = -c[0]
        t[1, 0] = -c[0]

        return t

    # three partons
    if n == 3:
        for i in range(3):
            for j in range(3):
                if i != j:
                    k = 3 - i - j
                    t[i, j] = 0.5 * (c[k] - c[i] - c[j])

        return t
    raise NotImplementedError('color dot products beyond 3 partons')
