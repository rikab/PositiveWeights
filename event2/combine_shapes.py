import os
import glob
import sys
import numpy as np

# event2 and data folders
EVENT2_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(EVENT2_FOLDER, '..', 'data')

# seed file pattern and output path
pattern = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EVENT2_FOLDER, 'shapes_seed*.dat')
output = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA_FOLDER, 'event2_shapes.npz')

# observable names in the order of shapes.inc
names = ['thrust', 'c_parameter', 'heavy_jet_mass', 'total_broadening', 'wide_broadening', 'eec', 'jade_y3', 'jade_y4']


# histogram and tail table of every observable in one seed file
def read_seed(path):

    blocks = {}
    current = None
    for line in open(path):
        if line.startswith('# hist') or line.startswith('# tail'):
            kind, index = line[2:].split()
            current = (kind, int(index) - 1)
            blocks[current] = []
            continue
        if line.startswith('#'):
            continue
        blocks[current].append([float(value) for value in line.split()])

    hist = np.stack([np.array(blocks[('hist', k)]) for k in range(len(names))])
    tail = np.stack([np.array(blocks[('tail', k)]) for k in range(len(names))])
    return hist, tail


# mean over equal-size seeds with errors down by sqrt(n)
files = sorted(glob.glob(pattern))
parsed = [read_seed(path) for path in files]
hists = np.stack([p[0] for p in parsed])
tails = np.stack([p[1] for p in parsed])
n_seeds = len(files)

# per observable: bin edges, coefficients and errors
out = {'names': np.array(names), 'n_seeds': n_seeds, 'nev_per_seed': int(open(files[0]).readline().split()[3])}
for k, name in enumerate(names):
    out[name + '_lo'] = hists[0, k, :, 0]
    out[name + '_hi'] = hists[0, k, :, 1]
    out[name + '_A'] = hists[:, k, :, 2].mean(axis=0)
    out[name + '_A_err'] = np.sqrt((hists[:, k, :, 3] ** 2).sum(axis=0)) / n_seeds
    out[name + '_B'] = hists[:, k, :, 4].mean(axis=0)
    out[name + '_B_err'] = np.sqrt((hists[:, k, :, 5] ** 2).sum(axis=0)) / n_seeds

    # integral above each cut
    out[name + '_cut'] = tails[0, k, :, 0]
    out[name + '_A_tail'] = tails[:, k, :, 1].mean(axis=0)
    out[name + '_A_tail_err'] = np.sqrt((tails[:, k, :, 2] ** 2).sum(axis=0)) / n_seeds
    out[name + '_B_tail'] = tails[:, k, :, 3].mean(axis=0)
    out[name + '_B_tail_err'] = np.sqrt((tails[:, k, :, 4] ** 2).sum(axis=0)) / n_seeds

np.savez(output, **out)
print(f'{n_seeds} seeds x {out["nev_per_seed"]} events -> {output}')
