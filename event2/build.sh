#!/bin/bash
set -e
cd "$(dirname "$0")"

# Seymour's stock files come from the reader
if [ ! -f event2_03.f ] || [ ! -f gbook.f ]; then
    echo "event2_03.f and gbook.f are missing from event2/, see README.md" >&2
    exit 1
fi

# strip the stock driver (first 11 lines) so our own PROGRAM links
sed -n '12,$p' event2_03.f > event2_core.f

# stub out gbook's pre-F90 IDATE and TIME calls
sed -e 's/CALL IDATE(IMON,IDAY,IYEAR)/IMON=0\n      IDAY=0\n      IYEAR=0/' -e "s/CALL TIME(CTIME)/CTIME='00:00:00'/" gbook.f > gbook_core.f

# thrust driver
gfortran -O2 -std=legacy -w -o e2thrust thrust_user.f event2_core.f gbook_core.f

# event shape driver
gfortran -O2 -std=legacy -w -o e2shapes shapes_main.f shapes_user.f shapes_obs.f event2_core.f gbook_core.f

# particle dump driver
gfortran -O2 -std=legacy -w -o e2dump dump_user.f event2_core.f gbook_core.f
