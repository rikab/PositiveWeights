import os
import glob
import sys
import numpy as np

# event2 and data folders
EVENT2_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(EVENT2_FOLDER, '..', 'data')

# seed file pattern and output path
pattern = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EVENT2_FOLDER, 'thrust_seed*.dat')
output = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA_FOLDER, 'event2_thrust.npz')

# seed files and SEMD tables
files = sorted(glob.glob(pattern))
semds = np.stack([np.loadtxt(path, comments='#') for path in files])
n_seeds = semds.shape[0]

# coefficients outside each SEMD ball radius, errors down by sqrt(n)
d_cut = semds[0, :, 0]
A_out = semds[:, :, 1].mean(axis=0)
A_out_err = np.sqrt((semds[:, :, 2] ** 2).sum(axis=0)) / n_seeds
B_out = semds[:, :, 3].mean(axis=0)
B_out_err = np.sqrt((semds[:, :, 4] ** 2).sum(axis=0)) / n_seeds

# events per seed from the header comment
nev_per_seed = int(open(files[0]).readline().split()[3])

# combined table
np.savez(output, d_cut=d_cut, A_out=A_out, A_out_err=A_out_err, B_out=B_out, B_out_err=B_out_err, n_seeds=n_seeds, nev_per_seed=nev_per_seed)
print(f'{n_seeds} seeds x {nev_per_seed} events -> {output}')
