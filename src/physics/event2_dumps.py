import numpy as np


# one seed with born sum and event count
def load_dump(path):

    # arrays and header
    with np.load(path) as loaded:
        dump = {key: loaded[key] for key in loaded.files}
    with open(path.replace('.npz', '.norm')) as norm:
        header = norm.readline().split()
    dump['n_events'] = int(header[3])
    dump['s0sum'] = float(header[6])
    return dump


# momenta as (E, px, py, pz) per parton
def dump_momenta(dump, kind):
    return dump[kind + '_p'][:, :, [3, 0, 1, 2]]


# flat event, order, weight and value of every entry
def flat_entries(dump, kind, values, entry_weights):

    # orders
    count = len(dump[kind + '_weight'])
    order = dump[kind + '_order'] if kind + '_order' in dump else np.ones(count, dtype=np.int32)

    # flattened entries
    shape = values.shape
    event = np.broadcast_to(dump[kind + '_event'][:, None], shape).ravel()
    order = np.broadcast_to(order[:, None], shape).ravel()
    weight = (dump[kind + '_weight'][:, None] * entry_weights).ravel()
    return event, order, weight, values.ravel()


# entries of every kind together
def all_entries(dump, entries):
    return (np.concatenate(column) for column in zip(*(flat_entries(dump, *entry) for entry in entries)))


# coefficient and error from per-event sums
def per_event_sums(dump, event, bins, weight, n_bins):

    # per-event sums in each bin
    keys = event.astype(np.int64) * n_bins + bins
    unique, inverse = np.unique(keys, return_inverse=True)
    per_event = np.bincount(inverse, weights=weight)

    # mean and error over events
    total = np.bincount(unique % n_bins, weights=per_event, minlength=n_bins) / dump['s0sum']
    square = np.bincount(unique % n_bins, weights=per_event ** 2, minlength=n_bins) / dump['s0sum'] ** 2
    return total, np.sqrt(np.maximum(square - total ** 2 / dump['n_events'], 0))


# A and B with errors summed in each bin
def dump_bin_sums(dump, entries, edges):

    # all kinds in one list of entries
    event, order, weight, values = all_entries(dump, entries)
    bins = np.digitize(values, edges) - 1
    inside = (bins >= 0) & (bins < len(edges) - 1)

    # A and B with errors
    out = []
    for chosen in (1, 2):
        mask = inside & (order == chosen)
        out += per_event_sums(dump, event[mask], bins[mask], weight[mask], len(edges) - 1)
    return out


# A and B per bin over every record kind together
def dump_histogram(dump, entries, edges):
    return [part / np.diff(edges) for part in dump_bin_sums(dump, entries, edges)]


# A and B integrated over low <= value < high
def dump_window(dump, entries, low, high):
    return [part[0] for part in dump_bin_sums(dump, entries, [low, high])]
