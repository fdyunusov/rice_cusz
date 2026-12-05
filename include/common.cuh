#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <stdexcept>

#include <algorithm>
#include <limits>

#ifdef DEBUG_CUDA
#define DBG_SYNC_STAGE(stage_name, stream) do { \
  cudaError_t err_last = cudaGetLastError(); \
  if (err_last != cudaSuccess) { \
    fprintf(stderr, "CUDA launch error at %s (%s:%d): %s\n", \
            (stage_name), __FILE__, __LINE__, cudaGetErrorString(err_last)); \
    exit(EXIT_FAILURE); \
  } \
  cudaError_t err_sync = cudaStreamSynchronize(stream); \
  if (err_sync != cudaSuccess) { \
    fprintf(stderr, "CUDA sync error at %s (%s:%d): %s\n", \
            (stage_name), __FILE__, __LINE__, cudaGetErrorString(err_sync)); \
    exit(EXIT_FAILURE); \
  } \
} while (0)
#else
#define DBG_SYNC_STAGE(stage_name, stream) ((void)0)
#endif

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(err__));                                      \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

inline double seconds_since(
    const std::chrono::high_resolution_clock::time_point& t0) {
  using clock = std::chrono::high_resolution_clock;
  return std::chrono::duration<double>(clock::now() - t0).count();
}

// Benchmarking struct
struct CompStats {
  size_t n = 0;
  size_t compressed_bytes = 0;
  double compress_s = 0.0;
  double decompress_s = 0.0;
  float max_abs_err = 0.0f;
  float eb = 0.0f;
  int rice_k = 0;

  double ratio() const {
    return n ? (double)(n * sizeof(float)) / (double)compressed_bytes : 0.0;
  }
  double compress_GBps() const {
    return compress_s > 0 ? (n * sizeof(float) / 1e9) / compress_s : 0.0;
  }
  double decompress_GBps() const {
    return decompress_s > 0 ? (n * sizeof(float) / 1e9) / decompress_s : 0.0;
  }
};

// DBG, check for nan and infinite in the dataset
static void inspect_float_slice(const std::vector<float>& x, size_t count) {
  size_t limit = std::min(count, x.size());
  float min_v = std::numeric_limits<float>::infinity();
  float max_v = -std::numeric_limits<float>::infinity();
  size_t nan_cnt = 0, inf_cnt = 0;

  for (size_t i = 0; i < limit; ++i) {
    float v = x[i];
    if (std::isnan(v)) {
      ++nan_cnt;
    } else if (std::isinf(v)) {
      ++inf_cnt;
    } else {
      if (v < min_v) min_v = v;
      if (v > max_v) max_v = v;
    }
  }

  fprintf(stderr,
          "[dbg] slice=%zu/%zu min=%g max=%g nan=%zu inf=%zu\n",
          limit, x.size(), min_v, max_v, nan_cnt, inf_cnt);
}