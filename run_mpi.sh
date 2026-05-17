#!/bin/bash
make clean
make

# for debugging
# mpirun -np 4 --mca opal_warn_on_missing_libcuda 0 build/simulate_mpi 20 20 0.05 1.0e2 5.0e-7 2.85e-7 1 2

mpirun -np 4 --mca opal_warn_on_missing_libcuda 0 build/simulate_mpi 400 20000 1 1.0e6 5.0e-7 2.85e-7 1 2
mpirun -np 4 --mca opal_warn_on_missing_libcuda 0 build/simulate_mpi 1000 20000 1 1.0e6 5.0e-7 2.85e-7 8 2
python src/plot_matrix.py
