import os
import glob
import numpy as np

# dumps folder next to this script
DUMPS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dumps')

# record layout of each e2dump stream
RECORDS = {'two': np.dtype([('event', '<i4'), ('weight', '<f8')]), 'three': np.dtype([('event', '<i4'), ('order', '<i4'), ('weight', '<f8'), ('p', '<f8', (3, 4))]), 'four': np.dtype([('event', '<i4'), ('order', '<i4'), ('weight', '<f8'), ('p', '<f8', (4, 4))])}


# one npz from the three streams of a seed
def convert(stem):

    # every field of every stream
    arrays = {}
    for kind, dtype in RECORDS.items():
        raw = np.fromfile(f'{stem}.{kind}', dtype=dtype)
        for field in dtype.names:
            arrays[f'{kind}_{field}'] = np.ascontiguousarray(raw[field])
    np.savez_compressed(f'{stem}.npz', **arrays)

    # check the npz before deleting raw streams
    with np.load(f'{stem}.npz') as back:
        same = sorted(back.files) == sorted(arrays) and all(np.array_equal(back[key], value) for key, value in arrays.items())
    if not same:
        raise RuntimeError(f'{stem}.npz differs from its raw streams')
    for kind in RECORDS:
        os.remove(f'{stem}.{kind}')
    print(f'{stem} converted', flush=True)


# every seed with raw streams
if __name__ == '__main__':
    for path in sorted(glob.glob(os.path.join(DUMPS_FOLDER, 'event2_dump_seed*.three'))):
        convert(path[:-len('.three')])
