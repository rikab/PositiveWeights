import numpy as np
import jax
from constants import C_F, N_C
from kinematics import pairwise_invariants

# double precision for the compiled antennae
jax.config.update("jax_enable_x64", True)


# invariants in antenna position labels
def antenna_invariants(s, perm):

    i1, i2, i3, i4 = perm
    s12, s13, s14 = s[:, i1, i2], s[:, i1, i3], s[:, i1, i4]
    s23, s24, s34 = s[:, i2, i3], s[:, i2, i4], s[:, i3, i4]
    return s12, s13, s14, s23, s24, s34, s13 + s14 + s34, s23 + s24 + s34, s12 + s13 + s14 + s23 + s24 + s34


# leading color sub antenna a04 of hep-ph/0505111
def antenna_a40(s, perm):

    s12, s13, s14, s23, s24, s34, s134, s234, s1234 = antenna_invariants(s, perm)
    t1 = (2 * s12 * s14 + 2 * s12 * s23 + 2 * s12 ** 2 + s14 ** 2 + s23 ** 2) / (2 * s13 * s24 * s34)
    t2 = (3 * s12 * s34 ** 2 - 4 * s12 ** 2 * s34 + 2 * s12 ** 3 - s34 ** 3) / (2 * s13 * s24 * s134 * s234)
    t3 = (3 * s12 * s23 - 3 * s12 * s34 + 4 * s12 ** 2 - s23 * s34 + s23 ** 2 + s34 ** 2) / (s13 * s24 * s134)
    t4 = 3 * (2 * s12 + s14 + s23) / (2 * s13 * s24)
    t5 = (4 * s12 + 3 * s23 + 2 * s24) / (s13 * s34)
    t6 = (s12 * s34 + s23 * s34 + s24 * s34) / (s13 * s134 ** 2)
    t7 = (3 * s12 * s24 + 6 * s12 * s34 - 4 * s12 ** 2 - 3 * s24 * s34 - s24 ** 2 - 3 * s34 ** 2) / (s13 * s134 * s234)
    t8 = (-6 * s12 - 3 * s23 - s24 + 2 * s34) / (s13 * s134)
    t9 = (2 * s12 * s14 + 2 * s12 * s23 + 2 * s12 ** 2 + 2 * s14 * s23 + s14 ** 2 + s23 ** 2) / (s24 * s34 * s134)
    t10 = (-4 * s12 - s14 - s23 + s34) / (s24 * s134)
    t11 = (s12 + 2 * s13 - 2 * s14 - s34) / s34 ** 2
    t12 = (2 * s12 * s14 ** 2 + 2 * s14 ** 2 * s23 + 2 * s14 ** 2 * s24) / (s34 ** 2 * s134 ** 2) - 2 * s12 * s14 * s24 / (s34 ** 2 * s134 * s234)
    t13 = (-2 * s12 * s14 - 4 * s14 * s24 + 2 * s14 ** 2) / (s34 ** 2 * s134)
    t14 = (-2 * s12 * s14 - 4 * s12 ** 2 + 2 * s14 * s24 - s14 ** 2 - s24 ** 2) / (s34 * s134 * s234)
    t15 = (-8 * s12 - 2 * s23 - 2 * s24) / (s34 * s134) + (s12 + s23 + s24) / s134 ** 2
    t16 = 3 * (2 * s12 + s14 - s24 - s34) / (2 * s134 * s234) + 1 / (2 * s134)

    return (t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8 + t9 + t10 + t11 + t12 + t13 + t14 + t15 + t16) / s1234


# subleading color sub antenna a04 tilde of hep-ph/0505111
def antenna_a40_tilde(s, perm):

    s12, s13, s14, s23, s24, s34, s134, s234, s1234 = antenna_invariants(s, perm)
    s13_23 = s13 + s23
    s14_24 = s14 + s24
    s13_14 = s13 + s14
    t1 = (1.5 * s12 * s34 ** 2 - 2 * s12 ** 2 * s34 + s12 ** 3 - 0.5 * s34 ** 3) / (s13 * s24 * s134 * s234)
    t2 = (3 * s12 * s23 - 3 * s12 * s34 + 4 * s12 ** 2 - s23 * s34 + s23 ** 2 + s34 ** 2) / (s13 * s24 * s134)
    t3 = s12 ** 3 / (s13 * s24 * s13_23 * s14_24)
    t4 = (0.5 * s12 * s14 + s12 ** 2) / (s13 * s24 * s13_23)
    t5 = (0.5 * s12 * s23 + s12 ** 2) / (s13 * s24 * s14_24)
    t6 = (3 * s12 + 1.5 * s14 + 1.5 * s23) / (s13 * s24)
    t7 = (s12 * s34 + s23 * s34 + s24 * s34) / (s13 * s134 ** 2)
    t8 = 2 * s12 ** 3 / (s13 * s134 * s234 * s13_23)
    t9 = (3 * s12 * s34 - s24 * s34 - 2 * s34 ** 2) / (s13 * s134 * s234)
    t10 = (s12 * s24 + s12 * s34 + 2 * s12 ** 2) / (s13 * s134 * s13_23)
    t11 = (-s23 - s24 + 2 * s34) / (s13 * s134)
    t12 = (s12 * s14 + s12 * s34 + 2 * s12 ** 2) / (s13 * s234 * s13_23)
    t13 = (-2 * s12 - 2 * s14 + s24 + 2 * s34) / (s13 * s234)
    t14 = 2 * s12 ** 3 / (s13 * s13_23 * s14_24 * s13_14)
    t15 = (s12 * s24 + 2 * s12 ** 2) / (s13 * s13_23 * s13_14)
    t16 = (s12 * s23 + 2 * s12 ** 2) / (s13 * s14_24 * s13_14)
    t17 = 2 * s12 / (s13 * s13_14) - 2 / s13 + (s12 + s23 + s24) / s134 ** 2
    t18 = (s12 - s34) / (s134 * s234)
    t19 = 1 / s134

    return (t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8 + t9 + t10 + t11 + t12 + t13 + t14 + t15 + t16 + t17 + t18 + t19) / s1234


# gluon orderings of the q qbar g g antennae
gluon_orderings = [(0, 1, 2, 3), (1, 0, 3, 2), (0, 1, 3, 2), (1, 0, 2, 3)]


# leading and subleading color antennae
@jax.jit
def qqgg_antennae(s):

    leading = sum(antenna_a40(s, ordering) for ordering in gluon_orderings)
    subleading = sum(antenna_a40_tilde(s, ordering) for ordering in gluon_orderings)
    return N_C * leading - subleading / N_C


# tree level q qbar g g over the two parton born without the gluon symmetry factor
def born_qqgg(p, alpha_s):

    # invariants in the (q, qbar, g, g) ordering
    s = pairwise_invariants(p)

    return 8 * np.pi * alpha_s * C_F * 4 * np.pi * alpha_s * np.asarray(qqgg_antennae(s))
