# EVENT2 reference runs

EVENT2 is the next-to-leading-order Monte Carlo for e+e- → jets by Catani and Seymour (Phys. Lett. B378 (1996) 287, Nucl. Phys. B485 (1997) 291). We run it at Q = 91.19 GeV with five flavors..

EVENT2's source is not in this repository. Put Mike Seymour's stock files `event2_03.f` (version 0.3) and `gbook.f` in `event2/`, then build and run:

    event2/build.sh
    event2/run.sh <thrust|shapes|dump>

- `thrust` gives the thrust distribution and the two-jet cross section.
- `shapes` gives the standard event shapes: thrust, C-parameter, heavy jet mass, total and wide broadening, the EEC, and the JADE three- and four-jet rates. These are the references for the three-jet results.
- `dump` saves EVENT2's events themselves, every three- and four-parton configuration with its weight. EVENT2's prediction for any new observable can then be computed in Python without rerunning EVENT2. 


The thrust and shapes runs are combined with

    python event2/combine_thrust.py
    python event2/combine_shapes.py



The dump run takes 13 GB of disk at the default settings, and histogramming one seed needs about 10 GB of memory:

    python event2/convert_dumps.py
    python event2/dump_isotropy.py
    python event2/dump_shapes.py event2/dumps/event2_dump_seedNN.npz
    python event2/dump_shapes.py combine

