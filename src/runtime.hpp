#pragma once
#include "ops.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <string>

namespace mini {
struct Layer {
  const float *att;
  Matrix qkv, out;
  const float *ff;
  Matrix up, down;
};
struct Model {
  int d, h, l, f, ctx;
  Vec weights;
  std::vector<Layer> layers;
  const float *emb, *scale;
  Matrix head;
  Model(const Model &) = delete;
  explicit Model(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    char magic[8];
    int32_t cfg[5];
    if (!file.read(magic, 8) ||
        std::string(magic, 8) != std::string("MINI01\0\0", 8) ||
        !file.read(reinterpret_cast<char *>(cfg), sizeof cfg))
      throw std::runtime_error("invalid MINI01 header");
    d = cfg[0];
    h = cfg[1];
    l = cfg[2];
    f = cfg[3];
    ctx = cfg[4];
    if (d <= 0 || d > 4096 || h <= 0 || h > d || d % h || (d / h) % 2 ||
        l <= 0 || l > 64 || f <= 0 || f > 16384 || ctx <= 0 || ctx > 8192)
      throw std::runtime_error("invalid dimensions");
    size_t n = size_t(d) * (513 + size_t(l) * (2 + 4 * d + 3 * f));
    file.seekg(0, std::ios::end);
    if (file.tellg() != std::streamoff(28 + n * 4))
      throw std::runtime_error("checkpoint length mismatch");
    file.seekg(28);
    weights.resize(n);
    if (!file.read(reinterpret_cast<char *>(weights.data()), n * 4))
      throw std::runtime_error("read weights");
    float *p = weights.data();
    auto take = [&](int len) {
      auto q = p;
      p += len;
      return q;
    };
    emb = take(256 * d);
    for (int i = 0; i < l; i++)
      layers.push_back({take(d),
                        {take(3 * d * d), 3 * d, d},
                        {take(d * d), d, d},
                        take(d),
                        {take(2 * f * d), 2 * f, d},
                        {take(d * f), d, f}});
    scale = take(d);
    head = {take(256 * d), 256, d};
  }
};

struct Slot {
  int token, pos;
  const std::vector<int> *table;
};
struct Pool {
  int page, d, l, peak = 0, used = 0;
  Vec data;
  std::vector<int> free;
  Pool(int pages, int page, int d, int l)
      : page(page), d(d), l(l), data(size_t(pages) * page * d * l * 2) {
    for (int i = pages - 1; i >= 0; i--)
      free.push_back(i);
  }
  void append(std::vector<int> &table, int pos) {
    if (pos % page)
      return;
    if (free.empty())
      throw std::runtime_error("KV allocation exceeded reservation");
    table.push_back(free.back());
    free.pop_back();
    peak = std::max(peak, ++used);
  }
  void release(std::vector<int> &table) {
    used -= int(table.size());
    free.insert(free.end(), table.begin(), table.end());
    table.clear();
  }
  float *kv(const Slot &s, int layer, int t) {
    size_t block = s.table->at(t / page);
    return data.data() + ((block * l + layer) * page + t % page) * 2 * d;
  }
};

struct Engine {
  Model &m;
  Linear &op;
  Pool &pool;
  Vec x, tmp, qkv, up, gate, att, score, logits;
  Engine(Model &m, Linear &op, Pool &p, int b)
      : m(m), op(op), pool(p), x(b * m.d), tmp(b * m.d), qkv(3 * b * m.d),
        up(2 * b * m.f), gate(b * m.f), att(b * m.d), score(m.ctx),
        logits(256 * b) {}
  size_t scratch_bytes() const {
    return 4 * (x.size() + tmp.size() + qkv.size() + up.size() + gate.size() +
                att.size() + score.size() + logits.size());
  }
  void attention(const Slot &s, int layer, float *q, float *y) {
    int d = m.d, n = d / m.h;
    float *cur = pool.kv(s, layer, s.pos);
    std::copy_n(q + d, 2 * d, cur);
    for (int off = 0; off < d; off += n) {
      rope(q + off, n, s.pos);
      rope(cur + off, n, s.pos);
      for (int t = 0; t <= s.pos; t++)
        score[t] =
            dot(q + off, pool.kv(s, layer, t) + off, n) / std::sqrt(float(n));
      softmax(score.data(), s.pos + 1);
      std::fill_n(y + off, n, 0.f);
      for (int t = 0; t <= s.pos; t++) {
        auto v = pool.kv(s, layer, t) + d + off;
        for (int j = 0; j < n; j++)
          y[off + j] += score[t] * v[j];
      }
    }
  }
  // One token per active sequence; all projections share a batch dimension.
  void step(const std::vector<Slot> &slots) {
    int b = slots.size(), d = m.d, f = m.f;
    for (int i = 0; i < b; i++)
      std::copy_n(m.emb + slots[i].token * d, d, x.data() + i * d);
    auto normalize = [&](const float *w) {
      for (int i = 0; i < b; i++)
        rms(x.data() + i * d, w, tmp.data() + i * d, d);
    };
    auto residual = [&](Matrix w, const Vec &input) {
      op.run(w, input.data(), tmp.data(), b);
      for (int j = 0; j < b * d; j++)
        x[j] += tmp[j];
    };
    for (int layer = 0; layer < m.l; layer++) {
      auto &a = m.layers[layer];
      normalize(a.att);
      op.run(a.qkv, tmp.data(), qkv.data(), b);
      for (int i = 0; i < b; i++)
        attention(slots[i], layer, qkv.data() + 3 * d * i, att.data() + i * d);
      residual(a.out, att);
      normalize(a.ff);
      op.run(a.up, tmp.data(), up.data(), b);
      for (int i = 0; i < b; i++)
        for (int j = 0; j < f; j++) {
          float z = up[2 * i * f + j];
          gate[i * f + j] = z / (1 + std::exp(-z)) * up[2 * i * f + j + f];
        }
      residual(a.down, gate);
    }
    normalize(m.scale);
    op.run(m.head, tmp.data(), logits.data(), b);
  }
};
} // namespace mini
