# isotropy solver library, renamed into place so running jobs keep the old one
cd "$(dirname "$0")"
gcc -O3 -march=native -fopenmp -shared -fPIC -o isotropy_solver.so.new isotropy.c -lm
mv isotropy_solver.so.new isotropy_solver.so
