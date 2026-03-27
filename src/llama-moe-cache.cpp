#include "llama-moe-cache.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <set>

bool llama_moe_cache::init(const llama_model & model, int main_gpu) {
    const auto & hparams = model.hparams;

    n_expert      = hparams.n_expert;
    n_expert_used = hparams.n_expert_used;

    if (n_expert == 0 || n_expert_used == 0) {
        LLAMA_LOG_WARN("%s: model is not MoE, expert cache disabled\n", __func__);
        return false;
    }

    n_layer = hparams.n_layer;
    device  = main_gpu;

    // resolve prefetch function from backend registry
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        auto * reg = ggml_backend_reg_get(i);
        auto fn = (llama_moe_prefetch_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_prefetch_range");
        if (fn) {
            prefetch_fn = fn;
            break;
        }
    }

    if (!prefetch_fn) {
        LLAMA_LOG_WARN("%s: no prefetch function found, expert cache disabled\n", __func__);
        return false;
    }

    // init per-layer LRU and tensor pointers
    lru.resize(n_layer);
    layers.resize(n_layer);

    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        layers[il] = {
            l.ffn_gate_exps,
            l.ffn_up_exps,
            l.ffn_down_exps,
            l.ffn_gate_up_exps,
        };
    }

    LLAMA_LOG_INFO("%s: expert cache initialized: %u layers, %u experts, %u active\n",
                   __func__, n_layer, n_expert, n_expert_used);

    return true;
}

void llama_moe_cache::prefetch() {
    if (!prefetch_fn) {
        return;
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip non-MoE layers (no expert tensors)
        if (!layers[il].ffn_gate_exps && !layers[il].ffn_gate_up_exps) {
            continue;
        }

        auto & l = lru[il];
        if (l.order.empty()) {
            continue;
        }

        // prefetch the top N most recently used experts
        // use 2x the active count to cover near-misses
        int prefetch_count = std::min((int)l.order.size(), (int)(n_expert_used * 2));
        int count = 0;
        for (auto it = l.order.begin(); it != l.order.end() && count < prefetch_count; ++it, ++count) {
            prefetch_expert(il, *it);
        }
    }
}

void llama_moe_cache::prefetch_expert(int layer, int expert_id) {
    const auto & lt = layers[layer];

    // for each expert tensor, prefetch the expert's slice
    // expert tensors are 3D: [inner_dim, outer_dim, n_expert]
    // expert slice = nb[2] bytes starting at expert_id * nb[2]
    ggml_tensor * tensors[] = {lt.ffn_gate_exps, lt.ffn_up_exps, lt.ffn_down_exps, lt.ffn_gate_up_exps};

    for (auto * t : tensors) {
        if (!t || !t->data) {
            continue;
        }

        // nb[2] is the stride between experts in the merged tensor
        size_t expert_stride = t->nb[2];
        size_t offset = (size_t)expert_id * expert_stride;
        void * ptr = (char *)t->data + offset;

        prefetch_fn(ptr, expert_stride, device);
        prefetches++;
    }
}

// static eval callback: observes ffn_moe_topk tensors during graph execution
bool llama_moe_cache::eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cache = (llama_moe_cache *)user_data;

    if (ask) {
        // we want to observe ffn_moe_topk tensors
        return strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    }

    // ask == false: tensor data is available, read expert indices and update LRU
    // parse layer index from tensor name "ffn_moe_topk-{il}"
    int il = atoi(t->name + 13);
    if (il < 0 || (uint32_t)il >= cache->n_layer) {
        return true;
    }

    // topk shape: [n_expert_used, n_tokens], type I32
    int n_used   = (int)t->ne[0];
    int n_tokens = (int)t->ne[1];
    int total    = n_used * n_tokens;

    // read data — the scheduler has synced the backend, so data is accessible
    std::vector<int32_t> indices(total);
    ggml_backend_tensor_get(t, indices.data(), 0, total * sizeof(int32_t));

    cache->update_lru(il, indices.data(), total);

    return true; // continue execution
}

void llama_moe_cache::update_lru(int layer, const int32_t * expert_ids, int count) {
    // collect unique experts (preserving first-seen order for recency)
    std::vector<int> unique_experts;
    std::set<int> seen;
    for (int i = 0; i < count; ++i) {
        int e = expert_ids[i];
        if (e >= 0 && (uint32_t)e < n_expert && seen.insert(e).second) {
            unique_experts.push_back(e);
        }
    }

    auto & l = lru[layer];

    for (int e : unique_experts) {
        auto it = l.map.find(e);
        if (it != l.map.end()) {
            l.order.erase(it->second);
            hits++;
        } else {
            misses++;
        }
        l.order.push_front(e);
        l.map[e] = l.order.begin();
    }
}

float llama_moe_cache::hit_rate() const {
    int64_t total = hits + misses;
    if (total == 0) return 0.0f;
    return 100.0f * (float)hits / (float)total;
}

void llama_moe_cache::print_stats() const {
    LLAMA_LOG_INFO("expert_cache: hit_rate=%.1f%% hits=%" PRId64 " misses=%" PRId64 " prefetches=%" PRId64 "\n",
                   hit_rate(), hits, misses, prefetches);
}

// wrapper callback that chains user callback with moe cache callback
bool llama_moe_cache_eval_ctx::callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = (llama_moe_cache_eval_ctx *)user_data;

    bool is_topk = strncmp(t->name, "ffn_moe_topk-", 13) == 0;

    if (ask) {
        bool user_wants = ctx->user_cb ? ctx->user_cb(t, true, ctx->user_data) : false;
        return is_topk || user_wants;
    }

    // ask == false: tensor data is available
    if (is_topk) {
        llama_moe_cache::eval_callback(t, false, ctx->cache);
    }
    if (ctx->user_cb) {
        return ctx->user_cb(t, false, ctx->user_data);
    }
    return true;
}
