import numpy as np
from observables import thrust_hemispheres, thrust, heavy_jet_mass, total_broadening, wide_broadening, c_parameter, jade_y3, angularity, eec, isotropy, ISOTROPY_AVAILABLE


# mean and statistical error
def mean_and_error(contribution):

    return np.mean(contribution), np.std(contribution) / np.sqrt(len(contribution))


# N_eff of a weighted sample
def effective_sample_size(contribution):

    return np.sum(contribution) ** 2 / np.sum(contribution ** 2)


# N_eff / N of single stream sampling at the best split
def single_stream_effective_fraction(radius_scan, n_unresolved, n_resolved):

    # root mean square weights
    unresolved_term = np.nan_to_num(np.abs(radius_scan["unresolved"]) * np.sqrt(n_unresolved / radius_scan["n_eff_unresolved"]))
    resolved_term = np.nan_to_num(np.abs(radius_scan["resolved"]) * np.sqrt(n_resolved / radius_scan["n_eff_resolved"]))

    # N_eff / N from the root mean squares
    return (radius_scan["total"] / (unresolved_term + resolved_term)) ** 2


# N_eff / N of stratified sampling at the best split
def separate_samples_effective_fraction(radius_scan, n_unresolved, n_resolved):

    # standard deviations
    unresolved_term = np.nan_to_num(np.abs(radius_scan["unresolved"]) * np.sqrt(np.maximum(n_unresolved / radius_scan["n_eff_unresolved"] - 1, 0)))
    resolved_term = np.nan_to_num(np.abs(radius_scan["resolved"]) * np.sqrt(np.maximum(n_resolved / radius_scan["n_eff_resolved"] - 1, 0)))

    # N_eff / N from the standard deviations
    return radius_scan["total"] ** 2 / (radius_scan["total"] ** 2 + (unresolved_term + resolved_term) ** 2)


# radius scan of unresolved(d) and resolved(d)
def scan(d_grid, unresolved, resolved):

    rows = []
    for d in d_grid:

        # event weights and means
        events = {'unresolved': unresolved(d), 'resolved': resolved(d)}
        means = {name: mean_and_error(contribution) for name, contribution in events.items()}

        # means, total, error, and effective sample sizes
        row = {name: mean for name, (mean, error) in means.items()}
        row['total'] = sum(mean for mean, error in means.values())
        row['error'] = np.sqrt(sum(error ** 2 for mean, error in means.values()))
        row.update({'n_eff_' + name: effective_sample_size(contribution) for name, contribution in events.items()})

        # N_eff of all pieces pooled
        row['n_eff_total'] = effective_sample_size(np.concatenate([contribution / len(contribution) for contribution in events.values()]))
        rows.append(row)

    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


# weighted histogram per unit observable and error
def histogram(value, contribution, edges):

    n = len(contribution)
    width = np.diff(edges)
    hist = np.histogram(value, bins=edges, weights=contribution)[0] / n / width
    error = np.sqrt(np.histogram(value, bins=edges, weights=contribution ** 2)[0]) / n / width

    return hist, error


# contribution of each event to each bin
def event_bin_contributions(values, weights, edges):

    n_events, n_entries = values.shape
    contribution = np.zeros((n_events, len(edges) + 1))
    np.add.at(contribution, (np.repeat(np.arange(n_events), n_entries), np.digitize(values, edges).ravel()), weights.ravel())

    return contribution[:, 1:-1]


# sum and sum of squares in each bin
def bin_sums(values, weights, edges):

    # bin index and weight of each entry
    index = np.digitize(values, edges)
    weights = np.broadcast_to(weights, values.shape)

    # entries of each event sorted by bin
    if values.shape[1] > 1:
        order = np.argsort(index, axis=1)
        index = np.take_along_axis(index, order, axis=1)
        weights = np.take_along_axis(weights, order, axis=1)

        # first entry of each run of equal bins
        new = np.ones(index.shape, dtype=bool)
        new[:, 1:] = index[:, 1:] != index[:, :-1]

        # summed weight and bin of each run
        weights = np.bincount(np.cumsum(new.ravel()) - 1, weights.ravel())
        index = index[new]

    # sum and sum of squares in each bin
    return np.stack([np.bincount(index.ravel(), weights.ravel(), len(edges) + 1)[1:-1], np.bincount(index.ravel(), weights.ravel() ** 2, len(edges) + 1)[1:-1]])


# histogram and error from bin sums
def histogram_from_sums(sums, n_samples, edges):

    width = np.diff(edges)

    return sums[0] / n_samples / width, np.sqrt(sums[1]) / n_samples / width


# observable functions by histogram name
OBSERVABLE_FUNCTIONS = {'thrust': thrust, 'heavy_jet_mass': heavy_jet_mass, 'total_broadening': total_broadening, 'wide_broadening': wide_broadening, 'c_parameter': c_parameter, 'jade_y3': jade_y3, 'angularity': angularity, 'isotropy': isotropy}

# observables built on the thrust hemispheres
HEMISPHERE_OBSERVABLES = {'thrust', 'heavy_jet_mass', 'total_broadening', 'wide_broadening', 'angularity'}


# EEC entries in cos chi or in z = (1 - cos chi)/2 with the self pairs at z = 0
def eec_entries(p, Q, name):

    # pair entries in cos chi
    cosines, pair_weights = eec(p, Q)
    if name == 'eec':
        return cosines, pair_weights

    # self pairs of total weight sum E_i^2 / Q^2
    self_weights = np.sum((p[:, :, 0] / Q) ** 2, axis=1, keepdims=True)
    return np.concatenate([(1 - cosines) / 2, np.zeros_like(self_weights)], axis=1), np.concatenate([pair_weights, self_weights], axis=1)


# values and entry weights of each named observable
def histogram_entries(p, Q, observables, hemispheres=None):

    # one thrust search for hemisphere observables
    if hemispheres is None and HEMISPHERE_OBSERVABLES.intersection(observables):
        hemispheres = thrust_hemispheres(p)

    # unit weight entries per event or EEC entries per pair
    entries = {}
    for name in observables:
        if name == 'isotropy' and not ISOTROPY_AVAILABLE:
            continue
        elif name in ('eec', 'eec_z'):
            entries[name] = eec_entries(p, Q, name)
        elif name in HEMISPHERE_OBSERVABLES:
            entries[name] = (OBSERVABLE_FUNCTIONS[name](p, Q, hemispheres=hemispheres)[:, None], np.ones((len(p), 1)))
        else:
            entries[name] = (OBSERVABLE_FUNCTIONS[name](p, Q)[:, None], np.ones((len(p), 1)))

    # entries by name
    return entries
