#!/bin/bash
set -e

echo '----------------- nvcc Info: -------------------'
nvcc --version

echo '----------------- Compiling --------------------'
mkdir -p "$HOME/tmp"
export TMPDIR=${SLURM_TMPDIR:-$HOME/tmp}

make clean
make ARCH=sm_61 NVCCFLAGS="-O3 -std=c++17 -DDEBUG_CUDA -Iinclude -arch=sm_61 -Xptxas=-v"

echo '----------------- Executing --------------------'
srun -v --exclusive \
     -p ClsParSystems \
     --time=1:00:00 \
     --gres=gpu:1080Ti:1 \
     ./sz_rice "$@"
