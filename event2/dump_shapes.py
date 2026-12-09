import os
import sys
import glob
import numpy as np

# event2 folder and physics modules
EVENT2_FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(EVENT2_FOLDER, '..', 'src'), os.path.join(EVENT2_FOLDER, '..', 'src', 'physics')]
from utils import monte_carlo
from event2_dumps import load_dump, dump_momenta, dump_histogram, dump_window
from semd import semd

# bin ranges of every observable
RANGES = {'thrust': (0, 0.5), 'c_parameter': (0, 1), 'heavy_jet_mass': (0, 0.5), 'total_broadening': (0, 0.5), 'wide_broadening': (0, 0.5), 'jade_y3': (0, 0.4), 'angularity': (0, 0.8), 'eec_z': (0, 1), 'isotropy': (0, 0.5)}
N_BINS = 100

# windows of the three-jet tables, on bin edges
WINDOWS = {'thrust': (0.05, 0.25), 'c_parameter': (0.2, 0.6), 'heavy_jet_mass': (0.05, 0.25), 'total_broadening': (0.05, 0.25), 'wide_broadening': (0.05, 0.2), 'jade_y3': (0.032, 0.248), 'angularity': (0.176, 0.408), 'eec_z': (0.1, 0.9), 'isotropy': (0.09, 0.225)}

# x_cut = 2 d_cut^2 / Q^2 of the three-jet region
X_CUTS = [1e-4, 1e-3, 1e-2]

# records per SEMD call
CHUNK = 1000000


# SEMD of each record to the back-to-back pair
def pair_distance(dump, kind):

    # momenta and the pair
    p = dump_momenta(dump, kind)
    Q = p[0, :, 0].sum()
    pair = np.array([[[0.5 * Q, 0, 0, 0.5 * Q], [0.5 * Q, 0, 0, -0.5 * Q]]])

    # chunk by chunk
    return np.concatenate([np.sqrt(semd(p[first:first + CHUNK], pair)) for first in range(0, len(p), CHUNK)]) / Q


# records of one dump outside one x_cut ball
def outside_dump(dump, kept):

    # born sum, event count and kept records
    sub = {'s0sum': dump['s0sum'], 'n_events': dump['n_events']}
    for kind in kept:
        sub.update({f'{kind}_{key}': dump[f'{kind}_{key}'][kept[kind]] for key in ('event', 'order', 'weight')})
    return sub


# values and entry weights of one record kind
def entries(dump, kind, isotropy):

    # event shapes and EEC in z
    p = dump_momenta(dump, kind)
    values = monte_carlo.histogram_entries(p, p[0, :, 0].sum(), ['thrust', 'heavy_jet_mass', 'total_broadening', 'wide_broadening', 'angularity', 'c_parameter', 'jade_y3', 'eec_z'])

    # isotropy from the stored transport values
    if isotropy is not None:
        values['isotropy'] = ((1 - isotropy[kind + '_isotropy'])[:, None], np.ones((len(p), 1)))
    return values


# A and B of every observable in one seed
def seed_histograms(path):

    # records and isotropy
    dump = load_dump(path)
    isotropy_path = path.replace('event2_dump_seed', 'isotropy_seed')
    isotropy = dict(np.load(isotropy_path)) if os.path.exists(isotropy_path) else None
    by_kind = {kind: entries(dump, kind, isotropy) for kind in ('three', 'four')}

    # records outside each x_cut ball
    distances = {kind: pair_distance(dump, kind) for kind in ('three', 'four')}
    outside = [{kind: distances[kind] > np.sqrt(x_cut / 2) for kind in distances} for x_cut in X_CUTS]
    cut_dumps = [outside_dump(dump, kept) for kept in outside]

    # two parton EEC pair and self terms
    width = 1.0 / N_BINS
    count = len(dump['two_weight'])
    back_to_back = ('two', np.tile([1 - width / 2, width / 2], (count, 1)), np.full((count, 2), 0.5))

    # histograms
    out = {'n_events': dump['n_events']}
    for name in by_kind['three']:
        edges = np.linspace(*RANGES[name], N_BINS + 1)
        histogram_entries = [(kind,) + by_kind[kind][name] for kind in ('three', 'four')] + ([back_to_back] if name == 'eec_z' else [])
        a, a_error, b, b_error = dump_histogram(dump, histogram_entries, edges)
        out.update({f'{name}_A': a, f'{name}_A_variance': a_error ** 2, f'{name}_B': b, f'{name}_B_variance': b_error ** 2})

        # window integral
        a, a_error, b, b_error = dump_window(dump, histogram_entries, *WINDOWS[name])
        out.update({f'{name}_window_A': a, f'{name}_window_A_variance': a_error ** 2, f'{name}_window_B': b, f'{name}_window_B_variance': b_error ** 2})

        # outside each x_cut ball
        out.update(cut_integrals(name, histogram_entries[:2], edges, outside, cut_dumps))
    return out


# full range, bins and window outside each ball
def cut_integrals(name, record_entries, edges, outside, cut_dumps):

    # A and B with errors at each cut
    cut = []
    for kept, cut_dump in zip(outside, cut_dumps):
        cut_entries = [(kind, values[kept[kind]], unit[kept[kind]]) for kind, values, unit in record_entries]
        cut.append(dump_window(cut_dump, cut_entries, *RANGES[name]) + dump_histogram(cut_dump, cut_entries, edges) + dump_window(cut_dump, cut_entries, *WINDOWS[name]))

    # A and B with variances
    out = {}
    for k, key in enumerate(('A', 'B')):
        out[f'{name}_cut_{key}'] = np.array([row[2 * k] for row in cut])
        out[f'{name}_cut_{key}_variance'] = np.array([row[2 * k + 1] for row in cut]) ** 2
        out[f'{name}_cut_bins_{key}'] = np.array([row[4 + 2 * k] for row in cut])
        out[f'{name}_cut_bins_{key}_variance'] = np.array([row[5 + 2 * k] for row in cut]) ** 2
        out[f'{name}_window_cut_{key}'] = np.array([row[8 + 2 * k] for row in cut])
        out[f'{name}_window_cut_{key}_variance'] = np.array([row[9 + 2 * k] for row in cut]) ** 2

    # largest value inside each ball
    if record_entries[0][1].shape[1] == 1:
        out[f'{name}_inside_max'] = np.array([max(np.max(values[~kept[kind]], initial=-np.inf) for kind, values, unit in record_entries) for kept in outside])
    return out


# mean over seeds with errors
def combine(paths, output):

    # observables every seed has
    seeds = [dict(np.load(path)) for path in paths]
    out = {'n_seeds': len(seeds), 'nev_per_seed': int(seeds[0]['n_events'])}
    names = [name for name in RANGES if all(f'{name}_A' in seed for seed in seeds)]

    # edges, means and errors
    for name in names:
        edges = np.linspace(*RANGES[name], N_BINS + 1)
        out[name + '_lo'] = edges[:-1]
        out[name + '_hi'] = edges[1:]
        for key in ('A', 'B'):
            out[f'{name}_{key}'] = np.mean([seed[f'{name}_{key}'] for seed in seeds], axis=0)
            out[f'{name}_{key}_err'] = np.sqrt(np.sum([seed[f'{name}_{key}_variance'] for seed in seeds], axis=0)) / len(seeds)

        # window, full range, and bins at each cut
        out[name + '_window'] = np.array(WINDOWS[name])
        out[name + '_cut'] = np.array(X_CUTS)
        for key in ('window_A', 'window_B', 'cut_A', 'cut_B', 'cut_bins_A', 'cut_bins_B', 'window_cut_A', 'window_cut_B'):
            out[f'{name}_{key}'] = np.mean([seed[f'{name}_{key}'] for seed in seeds], axis=0)
            out[f'{name}_{key}_err'] = np.sqrt(np.sum([seed[f'{name}_{key}_variance'] for seed in seeds], axis=0)) / len(seeds)

        # largest value inside each ball
        if f'{name}_inside_max' in seeds[0]:
            out[f'{name}_inside_max'] = np.max([seed[f'{name}_inside_max'] for seed in seeds], axis=0)

        # coefficients at each cut
        for k, x_cut in enumerate(X_CUTS):
            print(f"{name} x_cut = {x_cut:.0e} full range A = {out[f'{name}_cut_A'][k]:.4f} +- {out[f'{name}_cut_A_err'][k]:.4f} B = {out[f'{name}_cut_B'][k]:.4f} +- {out[f'{name}_cut_B_err'][k]:.4f}, window {WINDOWS[name]} A = {out[f'{name}_window_cut_A'][k]:.4f} +- {out[f'{name}_window_cut_A_err'][k]:.4f} B = {out[f'{name}_window_cut_B'][k]:.4f} +- {out[f'{name}_window_cut_B_err'][k]:.4f}")

    # one table
    np.savez(output, **out)
    print(f'{len(seeds)} seeds, {", ".join(names)} -> {output}')


# histograms of one seed or the combined table
if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: python event2/dump_shapes.py <event2/dumps/event2_dump_seedNN.npz | combine>')
    if sys.argv[1] == 'combine':
        combine(sorted(glob.glob(os.path.join(EVENT2_FOLDER, 'dumps', 'shapes_seed*.npz'))), os.path.join(EVENT2_FOLDER, '..', 'data', 'event2_dump_shapes.npz'))
    else:
        np.savez(sys.argv[1].replace('event2_dump_seed', 'shapes_seed'), **seed_histograms(sys.argv[1]))
