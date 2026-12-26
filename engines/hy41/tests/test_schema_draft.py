#!/usr/bin/env python3
"""CPU test, no GPU: with a JSON schema the drafter stays on, and the replies are those of the engine without it.
The real engine and the real schema code run against a made-up model that often wants words the schema forbids.
Greedy: token for token the same as HY41_SCHEMA_DRAFT=0. Sampled: the same odds, worked out exactly for a small schema."""
import concurrent.futures as cf, json, os, pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["name", "kind", "tags", "at"], "properties": {
    "name": {"type": "string", "maxLength": 24}, "kind": {"enum": ["red", "green", "greener"]},
    "tags": {"type": "array", "items": {"type": "string", "maxLength": 12}},
    "at": {"type": "object", "additionalProperties": False, "required": ["x", "ok"],
           "properties": {"x": {"type": "integer", "minimum": 0, "maximum": 9999}, "ok": {"type": "boolean"}}}}}

code = r'''
#include "fake_engine_parts.h"
#include "hy41_json_fsm.h"
#include "hy41_sampling.h"
#include <cmath>
#include <cstdio>
#include <map>
using namespace hy41;
using namespace hy41::json_fsm;
static const char* pieces[] = {"{\"", "\":", "\": ", "\": \"", "\",", "\", \"", "\"}", "\"]", "{\"name", "name", "kind", "tags", "at", "gre", "green", "ener", "red",
    "true", "false", "tr", "[\"", "],", "], \"", "}}", "12", "007", "Sure", " here", "```json", "\n", "  ", "hello", " wor", "ld", "\\", "\\u00", "\xC3", "\xA9", "null", "</think>"};
static const int kPieces = 256 + sizeof(pieces) / sizeof(*pieces);
static std::string bytes_of(int t) { return t < 256 ? std::string(1, char(t)) : t < kPieces ? pieces[t - 256] : ""; }
static uint32_t mix(uint32_t h) { h ^= h >> 16; h *= 0x7feb352d; h ^= h >> 15; h *= 0x846ca68b; return h ^ (h >> 16); }

static uint32_t salt = 1;
static float spread = 9.0f;
// Every logit depends on the last six words, so one wrong word changes everything after it
static void model(const int32_t* text, int n, float* l, int vocab) {
    uint32_t h = mix(salt * 7919);
    for (int i = std::max(0, n - 6); i < n; ++i) h = mix(h * 31 + text[i]);
    std::fill(l, l + vocab, -30.0f);
    for (int t = 1; t < kPieces; ++t) l[t] = (t < 256 ? 0.0f : 3.0f) + spread * (mix(h + t * 2654435761u) % 65536) / 65536.0f;
    for (int t : {9, 10, 13, 32}) l[t] = -10.0f;
    l['"'] += 4; l['}'] += 3; l[kEosTokId % vocab] = 5.0f + (h % 9);
}
static std::vector<int32_t> said;     // prompt and reply so far
static uint32_t guesses = 0;

int main(int argc, char** argv) {
    const std::string mode = argv[1];
    CompiledSchema schema; std::string err;
    if (!CompiledSchema::compile(argv[2], schema, &err)) { std::puts(err.c_str()); return 2; }
    VocabIndex vocab;
    vocab.build(kVocab, bytes_of, [](int) { return false; }, kEosTokId);
    BitmaskLruCache cache;

    EngineConfig cfg; cfg.max_seq_len = 4096; cfg.enable_engram = false; cfg.enable_graphs = false; cfg.world_size = std::atoi(argv[3]);
    Hy41Engine e;
    if (!e.init(cfg, &err)) return 2;
    fake::target_logits = model;
    std::vector<float> l(kVocab);
    std::vector<int32_t> ahead;
    size_t asked = 0;
    bool thinking = false;
    fake::draft_word = [&](int32_t prev) {   // what the target would say, but one time in four without the mask and one time in eight plain wrong
        if (ahead.empty() || ahead.back() != prev || ahead.size() < said.size() || !std::equal(said.begin(), said.end(), ahead.begin()) || ahead.size() - said.size() >= 7) ahead = said;
        const uint32_t luck = mix(++guesses) % 8;
        std::vector<uint64_t> bits(vocab.bitset_words(), ~0ull);
        if (luck > 2) { JsonSchemaConstrainedSession s(schema, vocab, &cache, thinking); s({ahead.begin() + asked, ahead.end()}, bits); }
        model(ahead.data(), ahead.size(), l.data(), kVocab);
        int w = luck == 0 ? 'q' : '"';
        for (int t = 0; luck && t < kPieces; ++t) if ((bits[t >> 6] >> (t & 63) & 1) && l[t] > l[w]) w = t;
        ahead.push_back(w);
        return w;
    };
    fake::draft_logits = [&](int slot, float* out, int n) { salt += 99 * slot; model(said.data(), said.size(), out, n); salt -= 99 * slot; for (int t : {'"', 'r', 'g', 'i', 'e', 'd'}) out[t] += 3; };

    SamplingParams sp;
    auto say = [&](std::vector<int32_t> prompt, StepTiming& tm) {
        JsonSchemaConstrainedSession session(schema, vocab, &cache, thinking);
        size_t last = 0;
        sp.logit_mask_fn = [&](const std::vector<int32_t>& g, std::vector<uint64_t>& bits) {
            if (g.size() < last) { std::puts("FAIL the mask was asked about a shorter text"); std::exit(1); }
            last = g.size(); session(g, bits);
        };
        said = prompt; asked = prompt.size(); ahead.clear();
        std::vector<int32_t> out, streamed;
        if (!e.generate(prompt, sp, out, &tm, [&](int32_t t) { said.push_back(t); streamed.push_back(t); return true; })) std::exit(3);
        if (out != streamed) { std::puts("FAIL reply and stream differ"); std::exit(1); }
        return out;
    };

    int bad = 0;
    if (mode == "greedy") {
        long words = 0, steps = 0, drafted = 0, taken = 0;
        std::vector<int32_t> before;
        for (int seed = 0; seed < 60; ++seed) {
            salt = 1000 + seed / 2; thinking = seed % 6 < 2; sp.max_tokens = seed % 5 == 4 ? 17 : 160;
            std::vector<int32_t> prompt(40 + seed); for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 300 + (i * 7 + seed) % 50;
            if (seed % 2) prompt.insert(prompt.end(), before.begin(), before.end());   // a long repeat to copy from
            StepTiming tm, was;
            setenv("HY41_SCHEMA_DRAFT", "0", 1); const auto a = say(prompt, was);
            setenv("HY41_SCHEMA_DRAFT", "1", 1); const auto b = say(prompt, tm);
            if (was.dfly_steps || !tm.dfly_steps) { std::puts("FAIL drafter on or off at the wrong time"); ++bad; }
            before = b;
            if (a != b) { std::printf("FAIL reply %d differs\n", seed); ++bad; }
            words += b.size(); steps += tm.dfly_steps; drafted += tm.dfly_drafted; taken += tm.dfly_accepted;
            std::string text; for (int32_t t : b) text += bytes_of(t);
            const size_t cut = thinking ? text.find("</think>") : 0;
            if (cut == std::string::npos) continue;
            if (thinking) text = text.substr(cut + 8);
            const bool done = b.back() == kEosTokId;
            std::printf("%s", done ? "JSON " : "PART "); for (unsigned char c : text) std::printf("%02x", c); std::puts("");
        }
        const char* sam = std::getenv("HY41_SAM");
        if ((drafted > guesses) != (sam && *sam == '1')) { std::puts("FAIL copied drafts expected with HY41_SAM=1 only"); ++bad; }
        std::printf("INFO %ld words in %ld steps, %ld of %ld drafts taken, %ld of them copied\n", words, steps, taken, drafted, drafted - guesses);
        if (!taken || taken == drafted) { std::puts("FAIL drafts must be both taken and refused"); ++bad; }
    } else {
        const std::vector<int32_t> prompt(20, 300);
        salt = 5; spread = 4.0f; sp.temperature = 0.9f; sp.top_p = mode == "sampled-top" ? 0.95f : 1.0f; sp.max_tokens = 3;
        std::map<std::vector<int32_t>, double> odds;      // exact, word by word through the mask
        std::function<void(std::vector<int32_t>, double)> walk = [&](std::vector<int32_t> r, double p) {
            if (r.size() == 3 || (!r.empty() && r.back() == kEosTokId)) { odds[r] += p; return; }
            std::vector<int32_t> text = prompt; text.insert(text.end(), r.begin(), r.end());
            std::vector<float> lg(kVocab), pr(kVocab); std::vector<uint64_t> bits;
            const int part = kVocab / cfg.world_size;
            for (int k = 0; k < cfg.world_size; ++k) model(text.data(), text.size(), lg.data() + k * part, part);
            JsonSchemaConstrainedSession s(schema, vocab); s(r, bits);
            for (int t = 0; t < kVocab; ++t) if (!(bits[t >> 6] >> (t & 63) & 1)) lg[t] = -1e30f;
            sampling_probs(lg.data(), kVocab, sp.temperature, sp.top_k, sp.top_p, pr.data());
            for (int t = 0; t < kVocab; ++t) if (pr[t] > 1e-6f) { auto q = r; q.push_back(t); walk(q, p * pr[t]); }
        };
        walk({}, 1.0);
        const int runs = std::atoi(argv[4]); StepTiming tm; long taken = 0, drafted = 0;
        std::map<std::vector<int32_t>, int> seen;
        for (int i = 0; i < runs; ++i) { sp.seed = mix(i + 1) * 2654435761ull; ++seen[say(prompt, tm)]; taken += tm.dfly_accepted; drafted += tm.dfly_drafted; }
        double chi = 0, rest_p = 0; int rest = runs, cells = 0;
        for (auto& [r, p] : odds) if (p * runs >= 8) { const double d = seen[r] - p * runs; chi += d * d / (p * runs); rest -= seen[r]; rest_p += p; ++cells; }
        const double left = (1 - rest_p) * runs;
        if (left >= 8) { chi += (rest - left) * (rest - left) / left; ++cells; }
        for (auto& [r, n] : seen) if (!odds.count(r)) { std::puts("FAIL a reply the mask forbids"); ++bad; }
        const double limit = (cells - 1) + 4 * std::sqrt(2.0 * (cells - 1)) + 4;
        std::printf("INFO %d replies, %d kinds, chi2 %.1f (limit %.1f), %ld of %ld drafts taken\n", runs, cells, chi, limit, taken, drafted);
        if (chi > limit || cells < 5 || !taken || taken == drafted) { std::puts("FAIL odds"); ++bad; }
    }
    return bad != 0;
}
'''


def complete(text):
    v = json.loads(text)
    assert set(v) == {"name", "kind", "tags", "at"} and v["kind"] in ("red", "green", "greener") and isinstance(v["tags"], list), text
    assert isinstance(v["name"], str) and type(v["at"]["x"]) is int and type(v["at"]["ok"]) is bool, text


def check(exe, name, env, *args):
    r = sp.run([exe, *args], env={**os.environ, **env}, capture_output=True, text=True)
    lines, ok, done = r.stdout.splitlines(), r.returncode == 0, 0
    for l in lines:
        if l.startswith("JSON "):
            try: complete(bytes.fromhex(l[5:]).decode()); done += 1
            except (ValueError, AssertionError, KeyError, TypeError) as e: ok = False; lines.append(f"FAIL not valid: {e!r}")
    if args[0] == "greedy" and done < 10: ok = False; lines.append(f"FAIL only {done} complete replies")
    note = "; ".join(l for l in lines if l.startswith(("INFO", "FAIL"))) or r.stderr[-300:]
    return ok, f"{'PASS' if ok else 'FAIL'} {name}: {note}" + (f", {done} complete and valid" if done else "")


if __name__ == "__main__":
    small = json.dumps({"enum": ["red", "rid", "green", "greener", "grab", 12, 127, True]})
    with tempfile.TemporaryDirectory() as t, cf.ThreadPoolExecutor(os.cpu_count()) as pool:
        exe = build(t, code)
        jobs = [pool.submit(check, exe, f"greedy, {w} rank{'s' * (w > 1)}{', no copying' * (not sam)}", {"HY41_SAM": str(sam)}, "greedy", json.dumps(SCHEMA), str(w))
                for w in (1, 2) for sam in (1, 0)]
        jobs += [pool.submit(check, exe, f"{m}, {w} rank{'s' * (w > 1)}", {}, m, small, str(w), "1500") for m, w in (("sampled", 1), ("sampled-top", 2))]
        results = [j.result() for j in jobs]
    print("\n".join(r[1] for r in results))
    sys.exit(not all(r[0] for r in results))
