#include "scheduler.hpp"
#include <iostream>
using namespace mini;
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  Model model(argv[1]);
  Host cpu(1);
  Pool pool(20, 4, model.d, model.l);
  Engine engine(model, cpu, pool, 2);
  {
    Scheduler scheduler(engine, 16);
    auto a = scheduler.submit("reverse rockchip=");
    for (int i = 0; i < 18; i++)
      scheduler.tick();
    auto b = scheduler.submit("copy qwen=");
    while (!scheduler.empty())
      scheduler.tick();
    if (scheduler.take(a).answer != "pihckcor" ||
        scheduler.take(b).answer != "qwen" || scheduler.refills != 1 ||
        scheduler.peak_batch != 2 || pool.used)
      return 1;
    scheduler.submit("upper linux=");
    scheduler.tick();
    if (pool.used != 1)
      return 1;
  }
  if (pool.used || pool.free.size() != 20)
    return 1;
  std::cout << "delayed arrival and scheduler teardown passed\n";
}
