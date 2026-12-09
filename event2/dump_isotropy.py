import os
import sys
import glob
import time
import numpy as np

# event2 folder and physics modules
EVENT2_FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(EVENT2_FOLDER, '..', 'src', 'physics'))
from observables import isotropy_transport, ISOTROPY_AVAILABLE
from event2_dumps import dump_momenta

# records per solver call
CHUNK = 500000


# isotropy of every record of one kind
def kind_isotropy(path, kind, label):

    # momenta as (E, px, py, pz)
    with np.load(path) as dump:
        p = dump_momenta(dump, kind)

    # chunk by chunk with a progress line
    values = np.zeros(len(p))
    worst = 0.0
    start = time.time()
    for first in range(0, len(p), CHUNK):
        values[first:first + CHUNK], residuals, steps = isotropy_transport(p[first:first + CHUNK])
        worst = max(worst, residuals.max())
        print(f'{label} {kind} {min(first + CHUNK, len(p))}/{len(p)} {time.time() - start:.0f} s worst residual {worst:.1e}', flush=True)

    return values, worst


# every seed not yet done
if __name__ == '__main__':

    # no isotropy without the solver library
    if not ISOTROPY_AVAILABLE:
        sys.exit(0)
    for path in sorted(glob.glob(os.path.join(EVENT2_FOLDER, 'dumps', 'event2_dump_seed*.npz'))):
        output = path.replace('event2_dump_seed', 'isotropy_seed')
        if os.path.exists(output):
            continue
        label = os.path.basename(path)[-6:-4]
        three, three_worst = kind_isotropy(path, 'three', label)
        four, four_worst = kind_isotropy(path, 'four', label)
        np.savez_compressed(output, three_isotropy=three, four_isotropy=four, three_worst_residual=three_worst, four_worst_residual=four_worst)
        print(f'{label} saved {output}', flush=True)
