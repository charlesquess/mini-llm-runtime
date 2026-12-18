// Replay a real GGUF Q4_K key projection with a synthetic hidden state.
#include "ops.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
using namespace mini;

static float half(const uint8_t *p) {
  int h = p[0] + 256 * p[1], exp = (h >> 10) & 31, m = h & 1023;
  if (exp == 31)
    throw std::runtime_error("nonfinite scale");
  float v =
      exp ? std::ldexp(float(m + 1024), exp - 25) : std::ldexp(float(m), -24);
  return (h & 32768) ? -v : v;
}
static void unpack(const uint8_t *b, float *out) {
  float d = half(b), dm = half(b + 2);
  const uint8_t *s = b + 4;
  for (int g = 0; g < 8; g++) {
    int scale = g < 4 ? s[g] & 63 : (s[4 + g] & 15) | ((s[g - 4] >> 6) << 4);
    int bias = g < 4 ? s[4 + g] & 63 : (s[4 + g] >> 4) | ((s[g] >> 6) << 4);
    for (int j = 0; j < 32; j++) {
      int q = (b[16 + 32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
      out[32 * g + j] = d * scale * q - dm * bias;
    }
  }
}
int main(int argc, char **argv) try {
  if (argc != 6)
    throw std::runtime_error(
        "qwen_k file norm_offset key_offset knorm_offset input");
  constexpr int d = 5120, k = 1024, head = 256;
  std::ifstream file(argv[1], std::ios::binary),
      input(argv[5], std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  input.exceptions(std::ios::failbit | std::ios::badbit);
  Vec x(d), w(d), z(d), kn(head), y(k), result(k);
  input.read(reinterpret_cast<char *>(x.data()), d * 4);
  file.seekg(std::stoll(argv[2]))
      .read(reinterpret_cast<char *>(w.data()), d * 4);
  file.seekg(std::stoll(argv[4]))
      .read(reinterpret_cast<char *>(kn.data()), head * 4);
  rms(x.data(), w.data(), z.data(), d, 1e-6f);
  file.seekg(std::stoll(argv[3]));
  std::array<uint8_t, 144> bytes;
  std::array<float, 256> block;
  for (auto &v : y) {
    for (int i = 0; i < d; i += 256) {
      file.read(reinterpret_cast<char *>(bytes.data()), 144);
      unpack(bytes.data(), block.data());
      v += dot(block.data(), z.data() + i, 256);
    }
  }
  for (int off = 0; off < k; off += head)
    rms(y.data() + off, kn.data(), result.data() + off, head, 1e-6f);
  std::cout.write(reinterpret_cast<char *>(y.data()), k * 4);
  std::cout.write(reinterpret_cast<char *>(result.data()), k * 4);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
