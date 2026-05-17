#!/bin/bash
make clean
make

build/simulate_nonmpi 400 20000 1 1.0e6 5.0e-7 2.85e-7 8 8
python src/plot_matrix.py

make clean
