#pragma once
#include "hy41_engine.h"

#include <functional>

namespace fake {
struct Counters {
    long kv_rows_outside = 0;        // KV rows written past the end of the cache
    long kv_rows_of_other_text = 0;  // KV rows read by attention that belong to another position or word
    long copies_outside = 0;         // cudaMemcpy past the end of a block
    long broadcasts = 0;             // Engram broadcasts this rank took part in
};
extern Counters count;
extern uint32_t engram_masks[4];     // Engram tables each other rank has
extern size_t memory, used;          // "GPU" memory there is in all (0 = report nothing free), and in use
extern std::vector<int32_t> text;     // all words so far: set it to the prompt when another chat takes over
extern long steps_left;              // control messages until the connection to the other ranks is lost (-1 = never)
extern int draft_calls;              // guesses the drafter made: every fourth is wrong
extern int peer_fd;                  // socket to the other rank's process (-1 = no other rank answers)
inline int32_t next_word(int32_t w) { return 1000 + (w * 31 + 7) % 50000; }

// A test can bring its own model: logits after text[0..n), the drafter's logits for a slot, its greedy guess after `prev`
extern std::function<void(const int32_t* text, int n, float* logits, int vocab)> target_logits;
extern std::function<void(int slot, float* logits, int vocab)> draft_logits;
extern std::function<int32_t(int32_t prev)> draft_word;
} // namespace fake
