#pragma once
// DS41J_GREETING_GUARD=1 (default 0): keep the experts of the first token away from every other token.
//
// In DeepSeek-V4.1-Flash-1214 a chain of 22 experts serves the begin-of-text token. On short prompts other tokens sometimes
// route into it, and the reply breaks ("Hello! How can\n can I help you today?") or stops half way. With the guard on, these
// experts can't be chosen at any position but 0; position 0 is routed exactly as before.
// Method and expert list: sgl-project/sglang#58929 (@yudian0504). The numbers belong to the 1214 weights only.
#include <cstdlib>
#include <cstring>

namespace ds41j {

inline constexpr int   kGreetingGuardLayers  = 40;
inline constexpr int   kGreetingGuardExperts = 384;
inline constexpr float kGreetingGuardBias    = -10000.0f;

struct GreetingGuardExpert { int layer, expert; };
inline constexpr GreetingGuardExpert kGreetingGuard[] = {
    {15, 355}, {16, 3},   {18, 147}, {20, 180}, {21, 320}, {22, 121}, {23, 268}, {24, 339}, {25, 244}, {26, 170}, {27, 223},
    {28, 7},   {29, 18},  {29, 243}, {30, 50},  {31, 370}, {33, 332}, {34, 344}, {35, 282}, {35, 316}, {35, 364}, {37, 290},
};

inline bool greeting_guard_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS41J_GREETING_GUARD");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// Copies a layer's router bias [384] and closes the guarded experts in the copy. False: the layer has none.
inline bool greeting_guard_bias(int layer, const float* bias, float* out) {
    bool any = false;
    for (const auto& g : kGreetingGuard) any = any || g.layer == layer;
    if (!any) return false;
    std::memcpy(out, bias, kGreetingGuardExperts * sizeof(float));
    for (const auto& g : kGreetingGuard) if (g.layer == layer) out[g.expert] = kGreetingGuardBias;
    return true;
}

}  // namespace ds41j
