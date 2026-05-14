#!/usr/bin/env bash

#SBATCH -c 32
#SBATCH -o logs/latest_p4.log

container="/data/courses/2026_dat471_dit066/containers/assignment6.sif"
dataset="/data/courses/2026_dat471_dit066/datasets/glove"

#glove.6B.50d.txt
#queries.txt
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

apptainer exec \
    --bind "$HOME" \
    --bind "$dataset:$HOME/a6-lsh/data" \
    $container \
    bash -c "./assignment6_problem4.py -D 50 -k 20 -L 10 data/glove.840B.300d.txt data/queries.txt;"
