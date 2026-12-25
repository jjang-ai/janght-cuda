"""DS41J_GREETING_GUARD: the expert table, the copied bias and the calls that must keep position 0 untouched."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
code = r"""
#include "ds41j_greeting_guard.h"
#include <cassert>
#include <set>
#include <utility>
int main() {
    using namespace ds41j;
    std::set<std::pair<int,int>> all; std::set<int> layers;
    for (auto g : kGreetingGuard) { all.insert({g.layer, g.expert}); layers.insert(g.layer); assert(g.layer >= 0 && g.layer < 40 && g.expert >= 0 && g.expert < 384); }
    assert(all.size() == 22 && layers.size() == 19 && !layers.count(36));
    float was[384], now[384];
    for (int e = 0; e < 384; ++e) was[e] = 0.25f * e;
    for (int l = 0; l < 40; ++l) {
        for (float& v : now) v = -1.f;
        const bool any = greeting_guard_bias(l, was, now);
        assert(any == (layers.count(l) == 1));
        for (int e = 0; any && e < 384; ++e) assert(now[e] == (all.count({l, e}) ? -10000.f : was[e]));
        for (int e = 0; e < 384; ++e) assert(was[e] == 0.25f * e);
    }
    assert(greeting_guard_on() == GUARD);
}
"""
for value, on in ((None, 0), ("0", 0), ("1", 1)):
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "guard"
        subprocess.run(["g++", "-std=c++20", "-Wall", "-Werror", f"-DGUARD={on}", "-I", str(root / "include"), "-x", "c++", "-", "-o", exe],
                       input=code, text=True, check=True, timeout=25)
        env = {} if value is None else {"DS41J_GREETING_GUARD": value}
        subprocess.run([exe], check=True, env=env, timeout=10)

# Every router call of the main model hands over the untouched bias; the drafter has its own experts and none.
engine = (root / "src/model/ds41j_engine.cu").read_text()
calls = [c.split(";", 1)[0] for c in engine.split("kernels::moe_router_1214(")[1:]]
assert len(calls) == 7
missing = [i for i, c in enumerate(calls) if "gate_bias_first" not in c]
assert len(missing) == 1 and "g1" in calls[missing[0]], missing   # the second half of a read never holds position 0
assert "gate_bias_first" not in (root / "src/model/ds41j_dspark.cu").read_text()
print("greeting guard: ok")
