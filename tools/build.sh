#!/usr/bin/env bash
set -eu
args=()
if [[ ${1:-} == cuda ]]; then
  args+=(-DENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER="${NVCC:-/usr/local/cuda/bin/nvcc}" -DCMAKE_CUDA_ARCHITECTURES="${ARCH:-86}")
  if [[ -n ${NCCL_ROOT:-} ]]; then
    args+=(-DENABLE_NCCL=ON -DNCCL_ROOT="$NCCL_ROOT")
  else
    args+=(-DENABLE_NCCL=OFF)
  fi
fi
dir=build-${1:-cpu}
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release "${args[@]}"
cmake --build "$dir" -j 3
