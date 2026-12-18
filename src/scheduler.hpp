#pragma once
#include "runtime.hpp"
#include <chrono>
#include <deque>
#include <functional>
#include <unordered_map>

namespace mini {
using Clock = std::chrono::steady_clock;
struct Request {
  std::string prompt, answer;
  std::vector<int> table;
  int next = 1, pos = 0, pages = 0, tokens = 0;
  double first = 0, last = 0, arrived = 0;
  bool done = false;
};

// Single-threaded. Enqueue between ticks. The callback sees 256 logits
// valid until the next tick. Completed requests can be moved out with take().
class Scheduler {
  Engine &engine;
  Pool &pool;
  int batch, limit, capacity, reserved = 0;
  size_t next_id = 0;
  std::deque<size_t> pending;
  std::vector<size_t> active;
  std::vector<Slot> slots;
  std::unordered_map<size_t, Request> requests;
  Clock::time_point start = Clock::now();

public:
  int peak_batch = 0, steps = 0, refills = 0;
  using Callback = std::function<void(size_t, int, const float *)>;
  Scheduler(Engine &e, int max_new)
      : engine(e), pool(e.pool), batch(e.logits.size() / 256), limit(max_new),
        capacity(pool.free.size()) {
    if (limit <= 0 || batch <= 0 || pool.used)
      throw std::invalid_argument("invalid scheduler configuration");
  }
  Scheduler(const Scheduler &) = delete;
  ~Scheduler() {
    for (auto id : active)
      pool.release(requests.at(id).table);
  }
  double elapsed() const {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
  }
  bool empty() const { return pending.empty() && active.empty(); }
  size_t submit(std::string prompt) {
    if (prompt.size() + limit > size_t(engine.m.ctx))
      throw std::runtime_error("context limit exceeded");
    Request r;
    r.pages = (int(prompt.size()) + limit + pool.page - 1) / pool.page;
    if (r.pages > capacity)
      throw std::runtime_error("insufficient KV pages for request");
    r.prompt = std::move(prompt);
    r.arrived = elapsed();
    requests.emplace(next_id, std::move(r));
    pending.push_back(next_id);
    return next_id++;
  }
  bool done(size_t id) const { return requests.at(id).done; }
  Request take(size_t id) {
    if (!done(id))
      throw std::logic_error("request still running");
    auto handle = requests.extract(id);
    return std::move(handle.mapped());
  }
  void tick(const Callback &on_token = {}) {
    if (empty())
      return;
    // Reserve worst-case capacity up front, allocate individual pages on
    // demand.
    const bool partial = !active.empty();
    while (!pending.empty() && int(active.size()) < batch) {
      auto id = pending.front();
      int n = requests.at(id).pages;
      if (reserved + n > capacity)
        break;
      reserved += n;
      if (partial)
        ++refills;
      active.push_back(id);
      pending.pop_front();
    }
    slots.clear();
    for (auto id : active) {
      auto &r = requests.at(id);
      pool.append(r.table, r.pos);
      slots.push_back({r.next, r.pos, &r.table});
    }
    peak_batch = std::max(peak_batch, int(active.size()));
    ++steps;
    engine.step(slots);
    for (size_t i = 0; i < active.size(); i++) {
      auto id = active[i];
      auto &r = requests.at(id);
      if (size_t(r.pos) < r.prompt.size()) {
        r.next = static_cast<unsigned char>(r.prompt[r.pos++]);
        continue;
      }
      auto y = engine.logits.data() + i * 256;
      if (on_token)
        on_token(id, r.tokens, y);
      r.next = int(std::max_element(y, y + 256) - y);
      r.last = elapsed() - r.arrived;
      if (++r.tokens == 1)
        r.first = r.last;
      if (r.next)
        r.answer.push_back(char(r.next));
      ++r.pos;
      if (!r.next || r.tokens == limit) {
        r.done = true;
        reserved -= r.pages;
        pool.release(r.table);
      }
    }
    active.erase(std::remove_if(active.begin(), active.end(),
                                [&](auto id) { return done(id); }),
                 active.end());
  }
};
} // namespace mini
