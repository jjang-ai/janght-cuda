// CPU stand-in for Hy41Engine, so the real server and tokenizer can be tested without a GPU.
// Replays the token ids in $FAKE_REPLY (one line per request, the last line repeats) and
// appends the prompt ids of each request to $FAKE_PROMPTS. $FAKE_DELAY_MS slows each token.
// $FAKE_FAIL_AFTER makes generate() fail after that many tokens.
#include "hy41_engine.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

namespace hy41 {
struct Hy41Engine::Workspace {};
namespace comm { DirectComm::~DirectComm() {} }
namespace engram { struct EngramProvider::Impl {}; EngramProvider::EngramProvider() {} EngramProvider::~EngramProvider() {} }

ModelWeights::~ModelWeights() {}
Hy41Engine::Hy41Engine() {}
Hy41Engine::~Hy41Engine() {}
bool Hy41Engine::init(const EngineConfig& cfg, std::string*) { cfg_ = cfg; return true; }
static std::atomic<bool> busy{false};
void Hy41Engine::stop_workers() { if (busy) std::abort(); } // the real one would talk to the workers in the middle of a step

bool Hy41Engine::generate(const std::vector<int32_t>& prompt, const SamplingParams& sp,
                          std::vector<int32_t>& out, StepTiming* tm, std::function<bool(int32_t)> on_token) {
    static int request = 0;
    busy = true;
    struct Done { ~Done() { busy = false; } } done;
    out.clear();
    std::ofstream log(std::getenv("FAKE_PROMPTS"), std::ios::app);
    for (int32_t id : prompt) log << id << ' ';
    log << std::endl;
    // $FAKE_SAMPLING gets the seed and top_k of each request
    if (const char* f = std::getenv("FAKE_SAMPLING")) std::ofstream(f, std::ios::app) << sp.seed << ' ' << sp.top_k << std::endl;

    if (const char* path = std::getenv("FAKE_PENALTIES"))
        std::ofstream(path) << sp.repetition_penalty << ' ' << sp.presence_penalty << ' ' << sp.frequency_penalty;

    std::ifstream f(std::getenv("FAKE_REPLY"));
    std::string line, next;
    for (int i = 0; i <= request && std::getline(f, next); ++i) line = next;
    ++request;
    const char* delay = std::getenv("FAKE_DELAY_MS");
    std::istringstream ids(line);
    int32_t id;
    std::vector<uint64_t> bitset;
    const char* fail = std::getenv("FAKE_FAIL_AFTER");
    while (ids >> id) {
        if (fail && static_cast<int>(out.size()) >= std::atoi(fail)) return false;
        if (delay) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(delay)));
        if (sp.logit_mask_fn) {
            bitset.assign((kVocab + 63) / 64, 0ULL);
            sp.logit_mask_fn(out, bitset);
            auto is_allowed = [&](int32_t tid) {
                return tid >= 0 && tid < kVocab &&
                       ((bitset[static_cast<size_t>(tid) >> 6] >> (tid & 63)) & 1ULL) != 0ULL;
            };
            if (!is_allowed(id)) {
                for (int32_t v = 0; v < kVocab; ++v) {
                    if (is_allowed(v)) { id = v; break; }
                }
            }
        }
        out.push_back(id);
        if ((on_token && !on_token(id)) || id == kEosTokId || static_cast<int>(out.size()) >= sp.max_tokens) break;
    }
    if (tm) {
        tm->prompt_tokens = static_cast<int>(prompt.size());
        tm->generated_tokens = static_cast<int>(out.size());
    }
    return true;
}
} // namespace hy41
