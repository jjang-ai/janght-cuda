// ============================================================================
// hy41_logprobs.cpp — writes a pack's word probabilities on fixed text, or compares a pack with
// probabilities written earlier by another one (for judging a smaller quant against NVFP4)
//
//   hy41_logprobs --pack <nvfp4> --tp 2 --peers ... --text a.txt --text b.txt --out ref.hylp
//   hy41_logprobs --pack <3bit>  --ref ref.hylp
//
// Each text file is one document, cut to --max-tokens. Tokens are fed 16 at a time, which uses the
// exact expert path. --context N first reads N tokens the way a prompt is read, so the scores after
// it include what the faster 4-bit prompt path costs (HY41_PREFILL_JANGHT_EXACT=1 for without).
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_engine.h"
#include "hy41_logprobs.h"
#include "hy41_server.h"

#include <cstdlib>
#include <fstream>
#include <iterator>

using namespace hy41;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    EngineConfig cfg;
    cfg.enable_dfly2 = false;
    std::string tok_path, out_path, ref_path;
    std::vector<std::string> texts;
    int max_tokens = 1024, context = 0;
    bool usage = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) { usage = true; break; }
        const std::string v = argv[++i];
        if      (a == "--pack")       cfg.pack_dir = v;
        else if (a == "--engram-dir") cfg.engram_dir = v;
        else if (a == "--tokenizer")  tok_path = v;
        else if (a == "--tp")         cfg.world_size = std::atoi(v.c_str());
        else if (a == "--tcp-port")   cfg.comm_cfg.tcp_port = std::atoi(v.c_str());
        else if (a == "--peer-ip")    cfg.comm_cfg.peer_ip = v;
        else if (a == "--peers") {
            for (size_t p = 0; p < v.size();) {
                const size_t c = std::min(v.find(',', p), v.size());
                cfg.comm_cfg.all_peer_ips.push_back(v.substr(p, c - p));
                p = c + 1;
            }
        }
        else if (a == "--max-seq")    cfg.max_seq_len = std::atoi(v.c_str());
        else if (a == "--text")       texts.push_back(v);
        else if (a == "--max-tokens") max_tokens = std::atoi(v.c_str());
        else if (a == "--context")    context = std::atoi(v.c_str());
        else if (a == "--out")        out_path = v;
        else if (a == "--ref")        ref_path = v;
        else usage = true;
    }
    const bool compare = !ref_path.empty();
    if (usage || cfg.pack_dir.empty() || context < 0 || (compare ? !texts.empty() || context > 0 : texts.empty() || out_path.empty())) {
        std::fprintf(stderr,
            "Usage: %s --pack <dir> [--tp 1|2|4 --peers ...] --text <file> [--text ...] --out <file> [--max-tokens 1024] [--context 0]\n"
            "       %s --pack <dir> [--tp 1|2|4 --peers ...] --ref <file> [--out <file>]   (text and context come from --ref)\n",
            argv[0], argv[0]);
        return 1;
    }

    std::vector<LpDoc> ref, docs;
    if (compare) {
        if (!lp_read(ref_path, ref) || ref.empty()) {
            std::fprintf(stderr, "[hy41_logprobs] Not a usable reference file: %s\n", ref_path.c_str());
            return 1;
        }
        for (const LpDoc& r : ref) {
            LpDoc d;
            d.context = r.context;
            d.tokens = r.tokens;
            docs.push_back(std::move(d));
        }
    } else {
        server::Hy41Tokenizer tok;
        std::string err;
        if (!tok.load(tok_path.empty() ? cfg.pack_dir + "/tokenizer.json" : tok_path, &err)) {
            std::fprintf(stderr, "[hy41_logprobs] Tokenizer error: %s\n", err.c_str());
            return 1;
        }
        for (const std::string& path : texts) {
            std::ifstream in(path, std::ios::binary);
            const std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            LpDoc d;
            d.context = context;
            d.tokens = tok.encode(s, false);
            if (static_cast<int>(d.tokens.size()) > max_tokens) d.tokens.resize(static_cast<size_t>(std::max(max_tokens, 0)));
            if (static_cast<int>(d.tokens.size()) < context + 2) {
                std::fprintf(stderr, "[hy41_logprobs] %s: %zu tokens, too short for --context %d\n", path.c_str(), d.tokens.size(), context);
                return 1;
            }
            docs.push_back(std::move(d));
        }
    }
    for (const LpDoc& d : docs) {
        for (int32_t t : d.tokens) {
            if (t < 0 || t >= kVocab) { std::fprintf(stderr, "[hy41_logprobs] Token id %d out of range\n", t); return 1; }
        }
        if (static_cast<int>(d.tokens.size()) > cfg.max_seq_len) {
            std::fprintf(stderr, "[hy41_logprobs] A document has %zu tokens, --max-seq is %d\n", d.tokens.size(), cfg.max_seq_len);
            return 1;
        }
    }

    Hy41Engine engine;
    std::string err;
    if (!engine.init(cfg, &err)) {
        std::fprintf(stderr, "[hy41_logprobs] Engine init error: %s\n", err.c_str());
        return 1;
    }

    constexpr int kRows = 16; // most logit rows of one step
    std::vector<float> logits(static_cast<size_t>(kRows) * kVocab);
    std::vector<double> n, nll, ref_nll, kl, top1;
    bool ok = true;
    for (size_t di = 0; ok && di < docs.size(); ++di) {
        LpDoc& d = docs[di];
        const int total = static_cast<int>(d.tokens.size()) - 1; // the last token is only predicted
        engine.reset_sequence();
        int32_t unused = 0;
        for (int p = 0; ok && p < d.context;) {
            const int m = std::min(cfg.prefill_chunk, d.context - p);
            ok = engine.forward_tokens(d.tokens.data() + p, m, 1, nullptr, false, &unused);
            p += m;
        }
        double s_nll = 0.0, s_ref = 0.0, s_kl = 0.0, s_top = 0.0;
        for (int p = d.context; ok && p < total;) {
            const int m = std::min(kRows, total - p);
            ok = engine.forward_tokens(d.tokens.data() + p, m, m, logits.data(), false, nullptr);
            for (int r = 0; ok && r < m; ++r) {
                const float* lg = logits.data() + static_cast<size_t>(r) * kVocab;
                d.pos.push_back(lp_summarize(lg, kVocab, d.tokens[static_cast<size_t>(p + r + 1)]));
                const LpPosition& q = d.pos.back();
                if (!std::isfinite(q.target_lp)) {
                    std::fprintf(stderr, "[hy41_logprobs] Document %zu, position %d: not a finite probability\n", di, p + r);
                    ok = false;
                    break;
                }
                s_nll -= q.target_lp;
                if (compare) {
                    const LpPosition& b = ref[di].pos[static_cast<size_t>(p + r - d.context)];
                    s_ref -= b.target_lp;
                    s_kl  += lp_kl(b, lg, kVocab);
                    s_top += b.top_id[0] == q.top_id[0];
                }
            }
            p += m;
        }
        if (!ok) break;
        const double c = static_cast<double>(d.pos.size());
        n.push_back(c); nll.push_back(s_nll); ref_nll.push_back(s_ref); kl.push_back(s_kl); top1.push_back(s_top);
        std::printf("doc %zu: %d positions, loss %.4f", di, static_cast<int>(c), s_nll / c);
        if (compare) std::printf(" (reference %.4f), KL %.5f, same top word %.2f%%", s_ref / c, s_kl / c, 100.0 * s_top / c);
        std::printf("\n");
    }
    engine.stop_workers();
    engine.destroy();
    if (!ok) {
        std::fprintf(stderr, "[hy41_logprobs] FAILED, nothing written\n");
        return 1;
    }

    const LpMean l = lp_mean(nll, n);
    std::printf("\nloss %.4f +- %.4f nats per token, perplexity %.3f\n", l.mean, l.stderr_, std::exp(l.mean));
    if (compare) {
        std::vector<double> diff(nll.size());
        for (size_t i = 0; i < diff.size(); ++i) diff[i] = nll[i] - ref_nll[i];
        const LpMean dl = lp_mean(diff, n), k = lp_mean(kl, n), t = lp_mean(top1, n);
        std::printf("loss change  %+.4f +- %.4f\nKL           %.5f +- %.5f nats\nsame top word %.2f%% +- %.2f\n",
                    dl.mean, dl.stderr_, k.mean, k.stderr_, 100.0 * t.mean, 100.0 * t.stderr_);
    }
    if (!out_path.empty()) {
        if (!lp_write(out_path, docs)) {
            std::fprintf(stderr, "[hy41_logprobs] Could not write %s\n", out_path.c_str());
            return 1;
        }
        std::printf("wrote %s\n", out_path.c_str());
    }
    return 0;
}
