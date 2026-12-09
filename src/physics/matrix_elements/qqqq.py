import numpy as np
import jax
from constants import C_F, N_C, N_F
from kinematics import pairwise_invariants
from matrix_elements.qqgg import antenna_invariants


# four quark sub antenna b04 of hep-ph/0505111
def antenna_b40(s, perm):

    s12, s13, s14, s23, s24, s34, s134, s234, s1234 = antenna_invariants(s, perm)
    t1 = (s12 * s13 * s14 + s13 * s14 * s23 - s13 ** 2 * s24) / (s34 ** 2 * s134 ** 2)
    t2 = (-s12 * s13 * s24 + s13 * s14 * s23 - s13 * s24 ** 2) / (s34 ** 2 * s134 * s234)
    t3 = (s12 * s13 + s13 * s23) / (s34 * s134 ** 2)
    t4 = (2 * s12 * s13 + s12 ** 2) / (2 * s34 * s134 * s234)
    t5 = s12 / (2 * s134 * s234)

    return (t1 + t2 + t3 + t4 + t5) / s1234


# identical flavor sub antenna c04 of hep-ph/0505111
def antenna_c40(s, perm):

    s12, s13, s14, s23, s24, s34, s134, s234, s1234 = antenna_invariants(s, perm)
    s123 = s12 + s13 + s23
    t1 = -s12 * s13 * s14 / (2 * s23 * s34 * s123 * s134)
    t2 = (-s12 * s13 * s24 + s13 * s14 * s24) / (2 * s23 * s34 * s134 * s234)
    t3 = -s13 * s24 ** 2 / (2 * s23 * s34 * s234 ** 2)
    t4 = -s12 * s13 / (s23 * s123 * s134)
    t5 = (-s12 * s14 - s12 * s34 - s12 ** 2 + s13 * s24) / (2 * s23 * s123 * s234)
    t6 = (s12 * s14 + s12 * s34 + s12 ** 2 + s13 * s24) / (2 * s23 * s134 * s234) - s13 / (2 * s123 * s134)
    t7 = (s12 * s24 + s14 * s24) / (s23 * s234 ** 2)
    t8 = (-s12 + s14) / (2 * s123 * s234)

    return (t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8) / s1234


# orderings of the different and identical flavor antennae
different_orderings = [(0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2)]
identical_orderings = [(0, 1, 2, 3), (0, 3, 2, 1), (1, 0, 3, 2), (1, 2, 3, 0)]

# identity, quark swap, antiquark swap, and both
quark_swaps = [[0, 1, 2, 3], [2, 1, 0, 3], [0, 3, 2, 1], [2, 3, 0, 1]]


# tree level q qbar q' qbar' summed over flavors in units of the two parton born
def born_qqqq(p, alpha_s):

    # quark and antiquark swaps averaged for a pointwise positive element
    return 0.25 * sum(born_qqqq_unsymmetrized(p[:, swap], alpha_s) for swap in quark_swaps)


# different flavor and identical flavor interference
@jax.jit
def qqqq_antennae(s):

    different = sum(antenna_b40(s, ordering) for ordering in different_orderings)
    identical = sum(antenna_c40(s, ordering) for ordering in identical_orderings)
    return N_F * different - identical / N_C


# four quark element of hep-ph/0505111 with partons 3 and 4 from the gluon
def born_qqqq_unsymmetrized(p, alpha_s):

    # invariants in the (q, qbar, q', qbar') ordering
    s = pairwise_invariants(p)

    return 8 * np.pi * alpha_s * C_F * 4 * np.pi * alpha_s * np.asarray(qqqq_antennae(s))
