import os
import time
import numpy as np
from phase_space.dalitz_sampler import dalitz_sampler
from phase_space.four_parton_sampler import four_parton_sampler
from cross_section import sample_3, sample_4
from utils.cache import sample_path, save_sample


# generate a missing sample and record the wall time
def generated_path(path, generate):

    if not os.path.exists(path):
        start = time.time()
        sample = generate()
        sample['generation_seconds'] = np.array([time.time() - start])
        save_sample(path, sample)
        print(f'generated {os.path.basename(path)} in {sample["generation_seconds"][0]:.0f} s', flush=True)

    return path


# Dalitz sampler events and weights above y_min
def three_parton_path(sampler, y_min, n_samples, seed, Q, alpha_s):
    return generated_path(sample_path(f'dalitz_{sampler}', n_samples, y_min, seed, Q, alpha_s), lambda: sample_3(*dalitz_sampler(n_samples, Q, np.random.default_rng(seed), y_min=y_min, sampler=sampler), Q, alpha_s))


# four parton sampler events and weights above y_min
def four_parton_path(sampler, y_min, n_samples, seed, Q, alpha_s):
    return generated_path(sample_path(f'four_parton_{sampler}', n_samples, y_min, seed, Q, alpha_s), lambda: sample_4(*four_parton_sampler(n_samples, Q, np.random.default_rng(seed), y_min=y_min, sampler=sampler), Q, alpha_s))
