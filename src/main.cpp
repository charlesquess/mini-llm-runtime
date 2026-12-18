#include "scheduler.hpp"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

using namespace mini;
int number(const char *val, int hi) {
  size_t end;
  int x = std::stoi(val, &end);
  if (val[end] || x < 1 || x > hi)
    throw std::runtime_error("invalid numeric option");
  return x;
}
int main(int argc, char **argv) try {
  if (argc < 2)
    throw std::runtime_error(
        "mini MODEL [--cuda] [--batch N] [--tp N] [--page N] [--pages N] "
        "[--new N] [--warmup] [--trace FILE] < prompts.txt");
  int batch = 4, tp = 1, page = 8, pages = 32, limit = 16;
  bool cuda = false;
  bool warmup = false;
  std::ofstream trace;
  std::string trace_path;
  for (int i = 2; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--warmup") {
      warmup = true;
      continue;
    }
    if (arg == "--cuda") {
      cuda = true;
      continue;
    }
    if (++i == argc)
      throw std::runtime_error("missing option value");
    if (arg == "--batch")
      batch = number(argv[i], 256);
    else if (arg == "--tp")
      tp = number(argv[i], 64);
    else if (arg == "--page")
      page = number(argv[i], 1024);
    else if (arg == "--pages")
      pages = number(argv[i], 65536);
    else if (arg == "--new")
      limit = number(argv[i], 8192);
    else if (arg == "--trace") {
      trace_path = argv[i];
    } else
      throw std::runtime_error("unknown option " + arg);
  }
  Model m(argv[1]);
  if (m.d % tp || m.f % tp)
    throw std::runtime_error("TP must divide both widths");
  std::vector<std::string> req;
  std::string prompt;
  while (std::getline(std::cin, prompt)) {
    if (!prompt.empty() && prompt.back() == '\r')
      prompt.pop_back();
    req.push_back(prompt);
  }
  if (req.empty())
    throw std::runtime_error("supply prompts on stdin");
  std::unique_ptr<Linear> op;
  std::string backend = "cpu";
#ifdef USE_NEON
  backend = "neon";
#endif
  if (cuda) {
#ifdef WITH_CUDA
    op = gpu(tp, batch, std::max({256, m.d * 3, 2 * m.f}));
    backend = "cuda-linear";
#else
    throw std::runtime_error("build with -DENABLE_CUDA=ON");
#endif
  } else
    op = std::make_unique<Host>(tp);
  if (size_t(pages) * page * m.d * m.l * 2 * sizeof(float) > (size_t(1) << 32))
    throw std::runtime_error("KV pool exceeds the CLI budget of 4 GiB");
  Pool pool(pages, page, m.d, m.l);
  Engine engine(m, *op, pool, batch);
  Scheduler::Callback save;
  if (!trace_path.empty()) {
    if (std::filesystem::exists(trace_path) &&
        std::filesystem::equivalent(trace_path, argv[1]))
      throw std::runtime_error("trace would overwrite model");
    trace.exceptions(std::ios::badbit | std::ios::failbit);
    trace.open(trace_path, std::ios::binary);
    save = [&](size_t id, int step, const float *y) {
      uint32_t key[2] = {uint32_t(id), uint32_t(step)};
      trace.write(reinterpret_cast<const char *>(key), 8);
      trace.write(reinterpret_cast<const char *>(y), 1024);
    };
  }
  // Run the same arrival pattern so the same GEMM shapes and weights are hot.
  double warmup_ms = 0;
  if (warmup) {
    Scheduler dry(engine, limit);
    for (const auto &text : req)
      dry.submit(text);
    while (!dry.empty())
      dry.tick();
    warmup_ms = dry.elapsed();
    if (pool.used || int(pool.free.size()) != pages)
      throw std::runtime_error("warmup KV leak");
    pool.peak = 0;
  }
  Scheduler scheduler(engine, limit);
  for (auto &prompt : req)
    scheduler.submit(std::move(prompt));
  while (!scheduler.empty())
    scheduler.tick(save);
  double elapsed = scheduler.elapsed();
  if (pool.used || int(pool.free.size()) != pages)
    throw std::runtime_error("KV leak");
  size_t tokens = 0;
  for (size_t i = 0; i < req.size(); i++) {
    auto r = scheduler.take(i);
    tokens += r.tokens;
    std::cout << "id=" << i << " ttft_ms=" << r.first << " tpot_ms=";
    if (r.tokens > 1)
      std::cout << (r.last - r.first) / (r.tokens - 1);
    else
      std::cout << "NA";
    std::cout << " tokens=" << r.tokens << " text=";
    for (unsigned char c : r.answer) {
      if (c >= 32 && c < 127 && c != '\\')
        std::cout << c;
      else
        std::cout << "\\x" << std::hex << std::setw(2) << std::setfill('0')
                  << int(c) << std::dec;
    }
    std::cout << "\n";
  }
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  std::cout << "backend=" << backend << " warmup_ms=" << warmup_ms
            << " tp=" << tp << " steps=" << scheduler.steps
            << " peak_batch=" << scheduler.peak_batch
            << " refills=" << scheduler.refills << " peak_pages=" << pool.peak
            << " free_pages=" << pool.free.size()
            << " kv_bytes=" << 4 * pool.data.size()
            << " weights_bytes=" << 4 * m.weights.size()
            << " scratch_bytes=" << engine.scratch_bytes()
            << " device_bytes=" << op->device_bytes()
            << " rss_peak_kib=" << ru.ru_maxrss << " total_ms=" << elapsed
            << " output_tok_s=" << tokens * 1000 / elapsed << "\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "error: " << e.what() << "\n";
  return 1;
}
