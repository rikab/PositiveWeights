# PositiveWeights (v1.0.0)
### By Rikab Gambhir and Andrew J. Larkoski

[![GitHub Project](https://img.shields.io/badge/GitHub--blue?style=social&logo=GitHub)](https://github.com/rikab/PositiveWeights)

`PositiveWeights` is a framework for generating positive-weight fixed-order events for e+e- -> hadrons with smeared matrix elements, as defined in ["Positive Smeared Matrix Elements at Next-to-Leading Order" (arxiv:XXXX.XXXXX)](https://arxiv.org/abs/XXXX.XXXXX). This codebase was used to perform all the analyses shown in this paper, and can be used to perform similar analyses.

![thumbnail](thumbnail.png)

Pictured: The smeared NNLO phase space. Events within $d_0$ of the LO phase space are unresolved at $d_0$. Events within $d_1$ of the NLO phase space are unresolved at $d_1$. All other events are resolved.

This repo contains::

- Smeared matrix elements for two-jet and three-jet production at NLO, and two-jet production at NNLO, in `src/physics`.
- Three- and four-parton phase space samplers, in `src/physics/phase_space`.
- Drivers for EVENT2, used as the fixed-order reference, in `event2`.
- An example notebook showing off basic usage.
- Notebooks reproducing every figure of the paper.

## Example Usage

For an example of how to use `PositiveWeights`, see the notebook **`EXAMPLE_3jet_thrust.ipynb`**. This notebook generates e+e- → 3 jets at NLO with smeared matrix elements and calculates thrust, at fixed smearing radii and at the critical radius.

The two-jet results can be reproduced with `nb_2jet_nlo.ipynb` and `nb_2jet_nnlo.ipynb`, and the three-jet results with `nb_3jet_nlo.ipynb`, `nb_3jet_critical_radius.ipynb`, `nb_3jet_observables.ipynb` and `nb_3jet_projection_bias.ipynb`. Other studies are labeled with `nb_` prefixes.



## Dependencies

The primary dependencies are `numpy`, `scipy` and `jax`. The plots are rendered using [rikabplotlib](https://github.com/rikab/rikabplotlib).


This repo makes heavy use of EVENT2, the next-to-leading-order Monte Carlo for e+e- → jets by Stefano Catani and Mike Seymour, for the purposes of comparison to our developed methods. EVENT2 implements the dipole subtraction method of ["The Dipole formalism for the calculation of QCD jet cross-sections at next-to-leading order" (arXiv:hep-ph/9602277)](https://arxiv.org/abs/hep-ph/9602277) and ["A General algorithm for calculating jet cross-sections in NLO QCD" (arXiv:hep-ph/9605323)](https://arxiv.org/abs/hep-ph/9605323). 

EVENT2 is necessary to run `nb_3jet_observables.ipynb`.


All credit for EVENT2 belongs to its authors. Its source is not distributed with this repo; see `event2/README.md`. If you use EVENT2 for your work, please also cite:

```bibtex
@article{Catani:1996jh,
    author = "Catani, S. and Seymour, M. H.",
    title = "{The Dipole formalism for the calculation of QCD jet cross-sections at next-to-leading order}",
    eprint = "hep-ph/9602277",
    archivePrefix = "arXiv",
    doi = "10.1016/0370-2693(96)00425-X",
    journal = "Phys. Lett. B",
    volume = "378",
    pages = "287--301",
    year = "1996"
}

@article{Catani:1996vz,
    author = "Catani, S. and Seymour, M. H.",
    title = "{A General algorithm for calculating jet cross-sections in NLO QCD}",
    eprint = "hep-ph/9605323",
    archivePrefix = "arXiv",
    doi = "10.1016/S0550-3213(96)00589-5",
    journal = "Nucl. Phys. B",
    volume = "485",
    pages = "291--419",
    year = "1997",
    note = "[Erratum: Nucl.Phys.B 510, 503--504 (1998)]"
}
```


## Citation

If you use this repo, please cite the corresponding paper, ["Positive Smeared Matrix Elements at Next-to-Leading Order" (arxiv:XXXX.XXXXX)](https://arxiv.org/abs/XXXX.XXXXX):

```bibtex
@article{XXXX:XXXX,
    author = "Gambhir, Rikab and Larkoski, Andrew J.",
    title = "{Positive Smeared Matrix Elements at Next-to-Leading Order}",
    eprint = "XXXX.XXXXX",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    year = "2026"
}
```

## Changelog

- v1.0.0: XX XXXX 2026. Official Release.

Based on the work in ["Positive Smeared Matrix Elements at Next-to-Leading Order" (arxiv:XXXX.XXXXX)](https://arxiv.org/abs/XXXX.XXXXX)

Bugs, Fixes, Ideas, or Questions? Contact me at gambhirb@ucmail.uc.edu
