#include "ops.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#ifdef WITH_NCCL
#include <nccl.h>
#endif
#include <string>
#include <unordered_map>

namespace mini {
namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
void check(cublasStatus_t e) {
  if (e != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS error " + std::to_string(int(e)));
}
#ifdef WITH_NCCL
void check(ncclResult_t e) {
  if (e != ncclSuccess)
    throw std::runtime_error(ncclGetErrorString(e));
}
#endif
struct Rank {
  int id = 0;
  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  std::unordered_map<const float *, float *> cache;
  float *input = nullptr, *out = nullptr;
  size_t bytes = 0;
  void alloc(float *&ptr, size_t n) {
    check(cudaMalloc(&ptr, n * 4));
    bytes += n * 4;
  }
  ~Rank() {
    cudaSetDevice(id);
    if (blas)
      cublasDestroy(blas);
    for (auto kv : cache)
      cudaFree(kv.second);
    cudaFree(input);
    cudaFree(out);
    if (stream)
      cudaStreamDestroy(stream);
  }
};
class Gpu : public Linear {
  std::vector<Rank> ranks;
#ifdef WITH_NCCL
  std::vector<ncclComm_t> comm;
#endif
public:
  Gpu(int parts, int batch, int width) : ranks(parts) {
    int count = 0;
    check(cudaGetDeviceCount(&count));
    if (parts > count)
      throw std::runtime_error("not enough visible GPUs for requested TP");
    for (int i = 0; i < parts; i++) {
      auto &r = ranks[i];
      r.id = i;
      check(cudaSetDevice(i));
      check(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking));
      check(cublasCreate(&r.blas));
      check(cublasSetStream(r.blas, r.stream));
      check(cublasSetMathMode(r.blas, CUBLAS_PEDANTIC_MATH));
      r.alloc(r.input, batch * width);
      r.alloc(r.out, batch * width);
    }
    if (parts > 1) {
#ifdef WITH_NCCL
      comm.resize(parts);
      check(ncclCommInitAll(comm.data(), parts, nullptr));
#else
      throw std::runtime_error("rebuild with ENABLE_NCCL");
#endif
    }
  }
  ~Gpu() override {
#ifdef WITH_NCCL
    for (auto c : comm)
      ncclCommDestroy(c);
#endif
  }
  size_t device_bytes() const override {
    size_t n = 0;
    for (auto &r : ranks)
      n += r.bytes;
    return n;
  }
  void run(Matrix w, const float *x, float *y, int b) override {
    int parts = ranks.size(), k = w.in / parts;
    if (w.in % parts)
      throw std::runtime_error("uneven TP");
    const float one = 1, zero = 0;
    for (auto &r : ranks) {
      check(cudaSetDevice(r.id));
      auto &dev = r.cache[w.w];
      // Each device stores only its input-channel slice of the immutable
      // matrix.
      if (!dev) {
        r.alloc(dev, size_t(w.out) * k);
        check(cudaMemcpy2DAsync(dev, k * 4, w.w + r.id * k, w.in * 4, k * 4,
                                w.out, cudaMemcpyHostToDevice, r.stream));
      }
      check(cudaMemcpy2DAsync(r.input, k * 4, x + r.id * k, w.in * 4, k * 4, b,
                              cudaMemcpyHostToDevice, r.stream));
      check(cublasSgemm(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, w.out, b, k, &one,
                        dev, k, r.input, k, &zero, r.out, w.out));
    }
#ifdef WITH_NCCL
    if (parts > 1) {
      check(ncclGroupStart());
      ncclResult_t status = ncclSuccess;
      for (auto &r : ranks) {
        auto e = ncclAllReduce(r.out, r.out, w.out * b, ncclFloat, ncclSum,
                               comm[r.id], r.stream);
        if (e != ncclSuccess)
          status = e;
      }
      check(ncclGroupEnd());
      check(status);
    }
#endif
    check(cudaSetDevice(0));
    check(cudaMemcpyAsync(y, ranks[0].out, b * w.out * 4,
                          cudaMemcpyDeviceToHost, ranks[0].stream));
    for (auto &r : ranks) {
      check(cudaSetDevice(r.id));
      check(cudaStreamSynchronize(r.stream));
    }
  }
};
} // namespace
std::unique_ptr<Linear> gpu(int parts, int batch, int max_width) {
  return std::make_unique<Gpu>(parts, batch, max_width);
}
} // namespace mini
