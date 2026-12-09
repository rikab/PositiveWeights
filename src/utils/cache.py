import os
import numpy as np


# project folder of the runs
RUNS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'runs'))


# folder of every sample and cache at one Q and alpha_s
def run_folder(Q, alpha_s):
    return os.path.join(RUNS_DIR, f'Q{Q:g}_alpha_s{alpha_s:g}')


# compressed dict of arrays
def save_sample(path, sample):

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    partial = path.replace('.npz', '.partial.npz')
    np.savez_compressed(partial, **sample)
    os.replace(partial, path)


# dict of arrays from a sample file
def load_sample(path):

    with np.load(path) as data:

        return {key: data[key] for key in data.files}


# sample file by generator, size, invariant cut, and seed at one Q and alpha_s
def sample_path(kind, n_samples, y_min, seed, Q, alpha_s):
    return os.path.join(run_folder(Q, alpha_s), 'samples', f'{kind}_{n_samples}_ymin{y_min:.1e}_seed{seed:03d}.npz')

