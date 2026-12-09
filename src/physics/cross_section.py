import numpy as np
from matrix_elements.qq import CONSTANT_QQ, smeared_two_loop_qq
from matrix_elements.qqg import born_qqg, constant_qqg
from matrix_elements.qqgg import born_qqgg
from matrix_elements.qqqq import born_qqqq
from semd import semd, semd_3_to_2, semd_4_to_3
from smeared import smeared_one_emission, critical_radius
from kinematics import events_from_dalitz
from utils.monte_carlo import histogram


# back to back pair along z
def back_to_back(Q):
    return np.array([[[0.5 * Q, 0.0, 0.0, 0.5 * Q], [0.5 * Q, 0.0, 0.0, -0.5 * Q]]])


# two parton sample of one back to back event
def sample_2(Q):
    return dict(p=back_to_back(Q), weight=np.ones(1), born=np.ones(1))


# three parton sample with born and distance
def sample_3(p, weight, Q, alpha_s):
    return dict(p=p, weight=weight, born=born_qqg(p, Q, alpha_s), d_min=np.sqrt(semd_3_to_2(p, Q)))


# four parton sample
def sample_4(p, weight, Q, alpha_s):

    value, y13, y23 = semd_4_to_3(p, Q)
    return dict(p=p, weight=weight, born=0.5 * born_qqgg(p, alpha_s) + born_qqqq(p, alpha_s), d_min=np.sqrt(value), d_min_2=np.sqrt(semd(p, back_to_back(Q))), y13_min=y13, y23_min=y23)


# four parton flavors
FOUR_PARTON_FLAVORS = ['q', 'qbar', 'g', 'g']

# flavor of each merged pair
MERGED_FLAVOR = {(0, 1): 'g', (0, 2): 'q', (0, 3): 'q', (1, 2): 'qbar', (1, 3): 'qbar', (2, 3): 'g'}


# three jet critical radius
def critical_radius_3jet(p, Q, alpha_s, leading_power):

    constant = constant_qqg(p, Q) if leading_power else None
    return critical_radius(p, Q, ['q', 'qbar', 'g'], alpha_s, constant)


# flavor ordered projection of each four parton event
def projected_3(sample, Q):

    p = events_from_dalitz(sample['y13_min'], sample['y23_min'], Q)
    p_four = sample['p']
    x = 2.0 * p_four[:, :, 0] / Q

    # flavor-kt distance of each pair
    flavored = [flavor != 'g' for flavor in FOUR_PARTON_FLAVORS]
    distances = []
    for i, j in MERGED_FLAVOR:
        cosine = np.sum(p_four[:, i, 1:] * p_four[:, j, 1:], axis=1) / np.linalg.norm(p_four[:, i, 1:], axis=1) / np.linalg.norm(p_four[:, j, 1:], axis=1)
        softer_flavored = np.where(p_four[:, i, 0] < p_four[:, j, 0], flavored[i], flavored[j])
        scale = np.where(softer_flavored, np.maximum(p_four[:, i, 0], p_four[:, j, 0]) ** 2, np.minimum(p_four[:, i, 0], p_four[:, j, 0]) ** 2)
        distances.append(2 * (1 - cosine) * scale / Q ** 2)
    chosen = np.argmin(np.stack(distances, axis=1), axis=1)

    # quark, antiquark, and gluon slots of the projection
    order = np.tile([0, 1, 2], (len(p), 1))
    for index, pair in enumerate(MERGED_FLAVOR):
        rows = chosen == index
        others = [k for k in range(4) if k not in pair]
        merged = np.stack([x[rows, others[0]], x[rows, others[1]], x[rows, pair[0]] + x[rows, pair[1]]], axis=1)
        pair_flavors = [FOUR_PARTON_FLAVORS[others[0]], FOUR_PARTON_FLAVORS[others[1]], MERGED_FLAVOR[pair]]
        flavors = np.array(pair_flavors)[np.argsort(merged, axis=1)]
        if sorted(pair_flavors) == ['g', 'q', 'qbar']:
            order[rows] = np.stack([np.argmax(flavors == flavor, axis=1) for flavor in ['q', 'qbar', 'g']], axis=1)

    # partons reordered by the chosen merge
    return np.take_along_axis(p, order[:, :, None], axis=1)


# smeared two parton point as a one event sample
def unresolved_2jet(d, Q, alpha_s, leading_power):

    constant = np.array([CONSTANT_QQ]) if leading_power else None
    return smeared_one_emission(back_to_back(Q), Q, ['q', 'qbar'], d, alpha_s, constant)


# two parton piece of the two jet NNLO cross section
def two_parton_2jet_nnlo(d, sample, Q, alpha_s):
    return sample['weight'] * sample['born'] * smeared_two_loop_qq(d, Q, alpha_s)


# resolved piece of the two jet cross section
def resolved_2jet(d, sample):
    return sample['weight'] * sample['born'] * (sample['d_min'] > d)


# three parton events past the cut radius d_cut smeared at radius d
def unresolved_3jet(d_cut, d, sample, Q, alpha_s, leading_power):

    # Leading Power constant
    constant = constant_qqg(sample['p'], Q) if leading_power else None

    # Born times the smeared weight past d_cut
    kept = (sample['weight'] > 0.0) & (sample['d_min'] > d_cut)
    return np.where(kept, sample['weight'] * sample['born'] * smeared_one_emission(sample['p'], Q, ['q', 'qbar', 'g'], d, alpha_s, constant), 0.0)


# resolved piece of the three jet cross section
def resolved_3jet(d_cut, d, sample):
    return resolved_2jet(d, sample) * (sample['d_min_2'] > d_cut)


# two jet spectrum at NLO in units of sigma0, per unit observable
def histogram_2jet_nlo(d, sample, observable, edges, Q, alpha_s, leading_power):

    hist_unresolved, error_unresolved = histogram(observable(back_to_back(Q), Q), unresolved_2jet(d, Q, alpha_s, leading_power), edges)
    hist_resolved, error_resolved = histogram(observable(sample['p'], Q), resolved_2jet(d, sample), edges)

    return hist_unresolved + hist_resolved, np.hypot(error_unresolved, error_resolved)


# minimal distance point inside each d_0
def minimal_distance_inside(sample, two_parton_radii, Q):

    # distance to two partons
    distance = np.sqrt(semd_3_to_2(projected_3(sample, Q), Q))
    return np.array([distance < d_0 for d_0 in two_parton_radii], dtype=float)


# four parton piece of the two jet NNLO cross section by region
def four_parton_2jet_nnlo(d_0, d_1, sample, inside):

    # regions of the four parton phase space
    weight = sample['weight'] * sample['born']
    near_three = (sample['d_min'] < d_1) & (sample['weight'] > 0.0)
    near_two = sample['d_min_2'] < d_0

    # resolved, counted nowhere, and counted twice
    resolved_weight = np.where(~near_three & ~near_two, weight, 0.0)
    missed = np.where(near_three & ~near_two, weight * inside, 0.0)
    double_counted = np.where(near_three & near_two, weight * (1.0 - inside), 0.0)
    return resolved_weight, missed, double_counted
