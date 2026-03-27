#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;

// function pointer type for backend-agnostic prefetch
typedef void (*llama_moe_prefetch_fn)(const void * ptr, size_t size, int device);

struct llama_moe_cache {
    // resolved via backend proc_address
    llama_moe_prefetch_fn prefetch_fn = nullptr;
    int device = 0;

    uint32_t n_layer       = 0;
    uint32_t n_expert      = 0;
    uint32_t n_expert_used = 0;

    // per-layer LRU: front = most recently used
    struct lru_state {
        std::list<int> order;
        std::unordered_map<int, std::list<int>::iterator> map;
    };
    std::vector<lru_state> lru;

    // pointers to model expert weight tensors (stable for model lifetime)
    struct layer_tensors {
        ggml_tensor * ffn_gate_exps    = nullptr;
        ggml_tensor * ffn_up_exps      = nullptr;
        ggml_tensor * ffn_down_exps    = nullptr;
        ggml_tensor * ffn_gate_up_exps = nullptr; // fused variant, may be null
    };
    std::vector<layer_tensors> layers;

    // stats
    int64_t hits       = 0;
    int64_t misses     = 0;
    int64_t prefetches = 0;

    bool init(const llama_model & model, int main_gpu);

    // issue prefetches for predicted-active experts based on LRU state
    void prefetch();

    // eval callback: observes ffn_moe_topk tensors during graph execution to update LRU
    static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data);

    float hit_rate() const;
    void  print_stats() const;

private:
    void update_lru(int layer, const int32_t * expert_ids, int count);
    void prefetch_expert(int layer, int expert_id);
};

// wraps the user's eval callback and the moe cache callback
struct llama_moe_cache_eval_ctx {
    llama_moe_cache * cache = nullptr;
    ggml_backend_sched_eval_callback user_cb = nullptr;
    void * user_data = nullptr;

    static bool callback(struct ggml_tensor * t, bool ask, void * user_data);
};
