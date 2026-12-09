#!/bin/bash
set -e
cd "$(dirname "$0")"

# chain to run
chain=$1
if [ "$chain" != thrust ] && [ "$chain" != shapes ] && [ "$chain" != dump ]; then
    echo "usage: event2/run.sh <thrust|shapes|dump> [seeds] [events per seed]" >&2
    exit 1
fi

# driver, seed files, defaults of the stored data/ table, and the RANGEN seeds of seed 0 with their steps
case $chain in
    thrust)
        binary=./e2thrust
        stem_format=thrust_seed%d
        seed_files='thrust_seed*.dat'
        output_suffix=.dat
        n_seeds=${2:-12}
        nev=${3:-100000000}
        seed1=12345
        step1=1111
        seed2=67890
        step2=2222
        ;;
    shapes)
        binary=./e2shapes
        stem_format=shapes_seed%d
        seed_files='shapes_seed*.dat'
        output_suffix=.dat
        n_seeds=${2:-20}
        nev=${3:-200000000}
        seed1=31415
        step1=2711
        seed2=27182
        step2=3141
        ;;
    dump)
        binary=./e2dump
        stem_format=dumps/event2_dump_seed%02d
        seed_files='dumps/*'
        mkdir -p dumps
        output_suffix=
        n_seeds=${2:-12}
        nev=${3:-1000000}
        seed1=51413
        step1=1999
        seed2=77777
        step2=3331
        ;;
esac

# old seed files of this chain would enter the combined table
old_files=$(compgen -G "$seed_files" || true)
if [ -n "$old_files" ]; then
    echo "move or delete the old $chain seed files first:" $old_files >&2
    exit 1
fi

# all three drivers
./build.sh

# seed i starts RANGEN at seed1 + i * step1 and seed2 + i * step2
pids=()
for i in $(seq 0 $((n_seeds - 1))); do
    stem=$(printf "$stem_format" $i)
    printf "%d %d %d\n%s\n" $nev $((seed1 + i * step1)) $((seed2 + i * step2)) "$stem$output_suffix" | $binary > "$stem.log" 2>&1 &
    pids+=($!)
done

# a crashed seed stops the chain before the combine
failed=""
for i in "${!pids[@]}"; do
    if wait ${pids[$i]}; then
        echo "$(date +%H:%M:%S) $chain seed $i done"
    else
        failed="$failed $i"
    fi
done
if [ -n "$failed" ]; then
    echo "$chain seeds$failed crashed, see their .log files" >&2
    exit 1
fi

# combined table in data/
case $chain in
    thrust)
        python combine_thrust.py
        ;;
    shapes)
        python combine_shapes.py
        ;;
    dump)
        python convert_dumps.py
        python dump_isotropy.py
        for path in dumps/event2_dump_seed*.npz; do
            python dump_shapes.py $path
        done
        python dump_shapes.py combine
        ;;
esac
