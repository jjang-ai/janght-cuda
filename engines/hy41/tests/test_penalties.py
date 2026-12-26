#!/usr/bin/env python3
"""CPU test, no GPU: repetition_penalty, presence_penalty and frequency_penalty give the same reply with the drafter as without it.
The real engine runs against a made-up model that likes to repeat itself. The right answer is worked out here word by word, counting afresh each time.
Greedy: token for token. Sampled: the same odds, worked out exactly. With all three off, the reply is the plain one."""
import concurrent.futures as cf, os, pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include "hy41_sampling.h"
#include <cmath>
#include <cstdio>
#include <map>
using namespace hy41;
using Words = std::vector<int32_t>;
static uint32_t mix(uint32_t h) { h ^= h >> 16; h *= 0x7feb352d; h ^= h >> 15; h *= 0x846ca68b; return h ^ (h >> 16); }

static uint32_t salt = 1;
static int words = 24;
static float spread = 3.0f;
// Logits above and below 0; they depend on the last two words, and the last word is liked again
static void model(const int32_t* text, int n, float* l, int vocab) {
    uint32_t h = mix(salt * 7919);
    for (int i = std::max(0, n - 2); i < n; ++i) h = mix(h * 31 + text[i]);
    std::fill(l, l + vocab, -30.0f);
    for (int t = 1; t <= words; ++t) l[t] = spread * (mix(h + t * 2654435761u) % 65536) / 65536.0f - 1.0f;
    if (n && text[n - 1] <= words) l[text[n - 1]] += 1.5f;
}
static SamplingParams sp;
static int world = 1;
static std::vector<float> scores(const Words& prompt, const Words& reply, bool penalties = true) {
    Words text = prompt; text.insert(text.end(), reply.begin(), reply.end());
    std::vector<float> l(kVocab);
    for (int k = 0, part = kVocab / world; k < world; ++k) model(text.data(), text.size(), l.data() + k * part, part);
    if (!penalties) return l;
    std::vector<int> in_prompt(kVocab), in_reply(kVocab);
    for (int32_t t : prompt) ++in_prompt[t];
    for (int32_t t : reply) ++in_reply[t];
    for (int t = 0; t < kVocab; ++t) {
        const int c = in_reply[t];
        if (c || in_prompt[t]) l[t] = l[t] > 0 ? l[t] / sp.repetition_penalty : l[t] * sp.repetition_penalty;
        if (c) l[t] -= sp.presence_penalty + sp.frequency_penalty * float(c);
        if (sp.logit_mask_fn && t % 5 == 3) l[t] = -1e30f;
    }
    return l;
}
static int best(const std::vector<float>& l) { return std::max_element(l.begin(), l.end()) - l.begin(); }

int main(int argc, char** argv) {
    const bool greedy = std::string(argv[1]) == "greedy";
    world = std::atoi(argv[2]);
    EngineConfig cfg; cfg.max_seq_len = 4096; cfg.enable_engram = false; cfg.enable_graphs = false; cfg.world_size = world;
    Hy41Engine e; std::string err;
    if (!e.init(cfg, &err)) return 2;
    fake::target_logits = model;
    Words prompt, said, ahead;
    uint32_t guesses = 0;
    fake::draft_word = [&](int32_t prev) {   // mostly right, sometimes blind to the penalties, sometimes plain wrong
        if (ahead.empty() || ahead.back() != prev || ahead.size() < said.size() || !std::equal(said.begin(), said.end(), ahead.begin()) || ahead.size() - said.size() >= 7) ahead = said;
        const uint32_t luck = mix(++guesses) % 8;
        const int w = luck == 0 ? 2 : best(scores(prompt, ahead, luck > 2));
        ahead.push_back(w);
        return w;
    };
    fake::draft_logits = [&](int, float* out, int n) { Words t = prompt; t.insert(t.end(), said.begin(), said.end()); model(t.data(), t.size(), out, n); };
    auto say = [&](StepTiming& tm) {
        said.clear(); ahead.clear();
        Words out;
        if (!e.generate(prompt, sp, out, &tm, [&](int32_t t) { said.push_back(t); return true; }) || out != said) { std::puts("FAIL generate"); std::exit(1); }
        return out;
    };
    int bad = 0;
    long total = 0, taken = 0, drafted = 0, changed = 0;
    if (greedy) {
        const float sets[][3] = {{1, 0, 0}, {1.3f, 0, 0}, {1, 0.7f, 0}, {1, 0, 0.4f}, {1.2f, 0.5f, 0.3f}, {0.9f, -0.5f, -0.1f}};
        for (int i = 0; i < 48; ++i) {
            salt = 100 + i / 12; sp.repetition_penalty = sets[i % 6][0]; sp.presence_penalty = sets[i % 6][1]; sp.frequency_penalty = sets[i % 6][2];
            sp.max_tokens = i % 7 == 6 ? 9 : 70;
            sp.logit_mask_fn = nullptr;
            if (i / 6 % 2) sp.logit_mask_fn = [](const Words&, std::vector<uint64_t>& bits) { for (int t = 0; t < kVocab; ++t) if (t % 5 != 3) bits[t >> 6] |= 1ull << (t & 63); };
            prompt.assign(30 + i, 0); for (size_t k = 0; k < prompt.size(); ++k) prompt[k] = 1 + k * 7 % 11;   // words 12 and up are not in the prompt
            Words right, plain;
            while (int(right.size()) < sp.max_tokens) right.push_back(best(scores(prompt, right)));
            const SamplingParams with = sp;
            sp.repetition_penalty = 1; sp.presence_penalty = sp.frequency_penalty = 0;
            while (int(plain.size()) < sp.max_tokens) plain.push_back(best(scores(prompt, plain)));
            sp = with;
            changed += right != plain;
            if (i % 12 == 0) {   // nothing set: the engine must take its usual way, where the GPU picks the word (a stand-in here, not model())
                StepTiming tm; sp.use_dfly2 = false;
                right = say(tm);
                if (right == plain) { std::puts("FAIL full scores fetched for a plain reply"); ++bad; }
            }
            for (bool draft : {false, true}) {
                StepTiming tm; sp.use_dfly2 = draft;
                if (say(tm) != right) { std::printf("FAIL reply %d, drafter %s\n", i, draft ? "on" : "off"); ++bad; }
                if (draft != (tm.dfly_steps > 0)) { std::puts("FAIL drafter on or off at the wrong time"); ++bad; }
                taken += tm.dfly_accepted; drafted += tm.dfly_drafted;
            }
            total += right.size();
        }
        std::printf("INFO %ld words, %ld of %ld drafts taken, the penalties changed %ld of 48 replies\n", total, taken, drafted, changed);
        if (changed < 25 || !taken || taken == drafted) { std::puts("FAIL the test checks too little"); ++bad; }
    } else {
        words = 4; spread = 1.5f; salt = 5; prompt.assign(20, 2);
        sp.temperature = 0.9f; sp.repetition_penalty = 1.3f; sp.presence_penalty = 0.6f; sp.frequency_penalty = 0.5f; sp.max_tokens = world == 1 ? 4 : 3;
        std::map<Words, double> odds;
        std::function<void(Words, double)> walk = [&](Words r, double p) {
            if (int(r.size()) == sp.max_tokens) { odds[r] += p; return; }
            std::vector<float> pr(kVocab);
            sampling_probs(scores(prompt, r).data(), kVocab, sp.temperature, sp.top_k, sp.top_p, pr.data());
            for (int t = 0; t < kVocab; ++t) if (pr[t] > 1e-6f) { auto q = r; q.push_back(t); walk(q, p * pr[t]); }
        };
        walk({}, 1.0);
        const int runs = 2000; std::map<Words, int> seen;
        for (int i = 0; i < runs; ++i) { StepTiming tm; sp.seed = mix(i + 1) * 2654435761ull; ++seen[say(tm)]; taken += tm.dfly_accepted; drafted += tm.dfly_drafted; }
        double chi = 0, rest_p = 0; int rest = runs, cells = 0;
        for (auto& [r, p] : odds) if (p * runs >= 8) { const double d = seen[r] - p * runs; chi += d * d / (p * runs); rest -= seen[r]; rest_p += p; ++cells; }
        const double left = (1 - rest_p) * runs;
        if (left >= 8) { chi += (rest - left) * (rest - left) / left; ++cells; }
        const double limit = (cells - 1) + 4 * std::sqrt(2.0 * (cells - 1)) + 4;
        std::printf("INFO %d replies, %d kinds, chi2 %.1f (limit %.1f), %ld of %ld drafts taken\n", runs, cells, chi, limit, taken, drafted);
        if (chi > limit || cells < 20 || !taken || taken == drafted) { std::puts("FAIL odds"); ++bad; }
    }
    return bad != 0;
}
'''


def check(exe, name, env, *args):
    r = sp.run([exe, *args], env={**os.environ, **env}, capture_output=True, text=True)
    note = "; ".join(l for l in r.stdout.splitlines() if l.startswith(("INFO", "FAIL"))) or r.stderr[-300:]
    return r.returncode == 0, f"{'PASS' if r.returncode == 0 else 'FAIL'} {name}: {note}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t, cf.ThreadPoolExecutor(os.cpu_count()) as pool:
        exe = build(t, code)
        jobs = [pool.submit(check, exe, f"greedy, {w} rank{'s' * (w > 1)}{', no copying' * (not sam)}", {"HY41_SAM": str(sam)}, "greedy", str(w))
                for w in (1, 2) for sam in (1, 0)]
        jobs += [pool.submit(check, exe, f"sampled, {w} rank{'s' * (w > 1)}", {}, "sampled", str(w)) for w in (1, 2)]
        results = [j.result() for j in jobs]
    print("\n".join(r[1] for r in results))
    sys.exit(not all(r[0] for r in results))
