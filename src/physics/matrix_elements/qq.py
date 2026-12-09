import numpy as np
from scipy.special import spence
from constants import C_F, C_A, T_R, ZETA3


# one loop constant of the SEMD soft function minus that of thrust
RESIDUAL_SOFT = -0.78500019563

# two jet constant in units of alpha_s / 2 pi
CONSTANT_QQ = C_F * (-1.0 + np.pi ** 2 / 3.0 + RESIDUAL_SOFT)

# inclusive e+e- -> hadrons coefficients in units of (alpha_s / 2 pi)^n
INCLUSIVE_NLO = 1.5 * C_F
INCLUSIVE_NNLO_BY_COLOR = {'CF2': -0.375 * C_F ** 2, 'CFCA': 0.25 * C_F * C_A * (61.5 - 44.0 * ZETA3), 'CFTR': 0.25 * C_F * T_R * (-22.0 + 16.0 * ZETA3)}
INCLUSIVE_NNLO = sum(INCLUSIVE_NNLO_BY_COLOR.values())


# dilogarithm
def dilog(x):
    return spence(1.0 - x)


# (alpha_s / 2 pi)^2 thrust cumulant coefficients by color with L = log 1/tau
def thrust_two_loop_by_color(big_l):

    cf2 = 2.0 * big_l ** 4 - 6.0 * big_l ** 3 + (6.5 - 2.0 * np.pi ** 2) * big_l ** 2 + (-2.25 + 2.0 * np.pi ** 2 - 4.0 * ZETA3) * big_l + 1.0 - 3.0 / 8.0 * np.pi ** 2 + 5.0 / 36.0 * np.pi ** 4 - 6.0 * ZETA3
    cfca = -11.0 / 3.0 * big_l ** 3 + (-169.0 / 36.0 + np.pi ** 2 / 3.0) * big_l ** 2 + (57.0 / 4.0 - 6.0 * ZETA3) * big_l - 61.0 / 12.0 - 53.0 / 108.0 * np.pi ** 2 + 11.0 / 360.0 * np.pi ** 4 + 71.0 / 3.0 * ZETA3
    cftr = 4.0 / 3.0 * big_l ** 3 + 11.0 / 9.0 * big_l ** 2 - 5.0 * big_l + 1.0 / 3.0 + 7.0 / 27.0 * np.pi ** 2 - 16.0 / 3.0 * ZETA3
    return {'CF2': C_F ** 2 * cf2, 'CFCA': C_F * C_A * cfca, 'CFTR': C_F * T_R * cftr}


# cumulative thrust distribution through two loops at tau = 2 d^2 / Q^2
def thrust_cumulant(big_l, a):

    one_loop = a * C_F * (-2.0 * big_l ** 2 + 3.0 * big_l - 1.0 + np.pi ** 2 / 3.0)
    return 1.0 + one_loop + a ** 2 * sum(thrust_two_loop_by_color(big_l).values())


# (alpha_s / 2 pi)^2 logs of the SEMD minus thrust soft function by color
def residual_soft_two_loop_by_color(big_l):
    return {'CF2': -2.0 * C_F ** 2 * RESIDUAL_SOFT * (big_l ** 2 - 1.5 * big_l), 'CFCA': C_F * C_A * RESIDUAL_SOFT * 11.0 / 3.0 * big_l, 'CFTR': -C_F * T_R * RESIDUAL_SOFT * 4.0 / 3.0 * big_l}


# SEMD minus thrust soft function through two loops
def residual_soft(big_l, a):
    return a * C_F * RESIDUAL_SOFT + a ** 2 * sum(residual_soft_two_loop_by_color(big_l).values())


# smeared two parton matrix element through two loops in units of the Born
def smeared_two_loop_qq(d, Q, alpha_s):

    a = alpha_s / (2.0 * np.pi)
    big_l = np.log(Q ** 2 / (2.0 * d ** 2))
    return thrust_cumulant(big_l, a) + residual_soft(big_l, a)
