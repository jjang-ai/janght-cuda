#pragma once

#include "ling33_config.h"
#include "ling33_engine.h"
#include "ling33_json_fsm.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ling33 {

// ============================================================================
// Production BPE Tokenizer + O(N) SpecialTokenTrie (zero BPE DoS!)
// + Exact Ling-3.3 Chat Template + <think> & <tool_call> Parsers
// ============================================================================
class Tokenizer {
public:
    bool load(const std::string& model_or_pack_dir, std::string* err = nullptr);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;
    int vocab_size() const noexcept { return static_cast<int>(id_to_piece_.size()); }
    bool is_special(int32_t id) const noexcept;

    // Exact Ling-3.3 chat template:
    //   <role>SYSTEM</role>...<|role_end|><role>HUMAN</role>...<|role_end|><role>ASSISTANT</role>
    struct ChatMessage {
        std::string role;    // system, user, assistant, tool
        std::string content;
        std::string reasoning_content;
        std::string tool_calls_raw;
        std::vector<std::string> call_ids{};
        std::string result_id{};
        bool split = false;  // the server's own reply: a </think> in content is text
        bool saved_thought = false;
    };
    std::string format_chat(
        const std::vector<ChatMessage>& messages,
        const std::string& tools_json = "",
        bool add_generation_prompt = true,
        bool enable_thinking = true,
        bool preserve_thinking = true,
        bool require_tool = false) const;

    // Decode pieces for JSON Schema FSM precompilation
    const std::vector<std::string>& pieces() const noexcept { return id_to_piece_; }

private:
    struct TrieNode {
        int32_t token_id = -1;
        std::unordered_map<uint8_t, int> next;
    };
    std::vector<TrieNode> special_trie_;
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, int> merge_ranks_;
    std::vector<uint8_t> is_special_;

    void bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const;
};

struct ServerConfig {
    std::string host            = "0.0.0.0";
    int         port            = 8000;
    std::string model_name      = "Ling-3.3-flash";
    std::string tokenizer_dir;
    bool        enable_thinking = true;
    int         sse_pace_ms     = 0; // least time between two streamed words. The model waits for it too, so it costs speed.
    SamplingParams sampling;          // for fields a request leaves out: the pack's generation_config.json
};

int run_http_server(Ling33Engine& engine, const Tokenizer& tok, const ServerConfig& cfg);

} // namespace ling33
