#!/usr/bin/env bash

#SBATCH --partition=short
#SBATCH -c 32
#SBATCH -o logs/latest_p1.log

container="/data/courses/2026_dat471_dit066/containers/assignment6.sif"
dataset="/data/courses/2026_dat471_dit066/datasets/glove"


apptainer exec \
    --bind "$HOME" \
    --bind "$dataset:$HOME/a6-lsh/data" \
    $container \
    bash -c "./assignment6_problem1.py data/glove.840B.300d.txt;"
