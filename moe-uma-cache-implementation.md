# MoE Expert Cache via CUDA Unified Memory
## Implementation Design for Claude Code

### Project Goal

Add expert-level GPU caching with LRU eviction and speculative prefetching for MoE models in llama.cpp, using CUDA Unified Memory (cudaMallocManaged). This enables running large MoE models like Mistral Small 4 (119B) at usable speeds on consumer GPUs with limited VRAM (e.g., 20 GB VRAM + 80 GB RAM).

Target: ~14-18 t/s on a single RTX 3090 with Mistral Small 4 Q4_K_M, versus ~8 t/s with current static CPU offloading.

---

## Repository Setup

```bash
# Clone the repo
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# Build with CUDA + Unified Memory support
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)

# Download a small MoE model for testing during development
# OLMoE-1B-7B is small enough to iterate fast, has 64 experts × 2 active
huggingface-cli download allenai/OLMoE-1B-7B-0924-Instruct-GGUF \
  olmoe-1b-7b-0924-instruct-q4_k_m.gguf --local-dir models/

# Verify it works with current MoE offloading
./build/bin/llama-bench -m models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  -ngl 99 -ot "exps=CPU" -p 512 -n 128

# Download Mixtral 8x7B for more realistic testing (optional, larger)
# huggingface-cli download TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF \
#   mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf --local-dir models/
```

### Key Source Files to Understand

Read these files before making changes:

```
src/llama-model.h          # llama_model struct, layer definitions, tensor storage
src/llama-model.cpp         # load_tensors() — where weights get assigned to backends
src/llama-context.cpp       # decode() loop — where graph is built and executed
src/llama-graph.cpp         # build_*() functions — graph construction including MoE dispatch
ggml/include/ggml-backend.h # ggml_backend_sched API, buffer types, tensor ops
ggml/src/ggml-cuda/ggml-cuda.cu  # CUDA backend — offload_op, buffer management
```

---

## Architecture Overview

```
CURRENT FLOW (with --cpu-moe / -ot exps=CPU):

  Expert tensors in CPU RAM ──► CPU computes expert matmuls
                                 ──► Results sent back to GPU via PCIe
  
  Problem: Every token pays PCIe round-trip latency for every active expert.


NEW FLOW (with --expert-cache):

  Expert tensors in CUDA Unified Memory (physically in CPU RAM)
       │
       │  cudaMemPrefetchAsync() for predicted active experts
       ▼
  Hot experts auto-migrated to GPU by CUDA driver
       │
       ▼
  GPU computes expert matmuls at full speed (cache hits)
  CPU computes expert matmuls for cold experts (cache misses, rare)
```

The key insight: CUDA Unified Memory (cudaMallocManaged) creates a single address space accessible from both CPU and GPU. The CUDA driver manages page migration automatically. We add intelligence by:

1. Predicting which experts will be needed (gating pre-evaluation on CPU)
2. Prefetching those experts' memory pages to GPU before they're needed
3. Hinting which experts are hot/cold so the driver makes better eviction decisions

---

## Implementation Plan

### Phase 1: Basic UMA Expert Allocation (~50 lines)

**Goal**: Expert tensors allocated via cudaMallocManaged instead of regular CPU malloc. No prefetching yet — just let the CUDA driver handle page faults reactively.

**Changes**:

**File: `src/llama-model.cpp` (in `load_tensors()`)**

When `--expert-cache` is enabled AND the model is MoE, allocate expert tensors using a CUDA Unified Memory buffer type instead of the regular CPU buffer type.

```cpp
// Pseudocode for the change in load_tensors()
// Currently, --cpu-moe puts experts in CPU buffer via override-tensor regex.
// New: when --expert-cache is set, use UMA buffer instead.

if (params.expert_cache && layer.is_moe_expert_tensor(tensor_name)) {
    // Use CUDA managed memory instead of CPU or GPU buffer
    buft = ggml_backend_cuda_buffer_type_managed(main_gpu_device);
} 
```

**File: `ggml/src/ggml-cuda/ggml-cuda.cu`**

Add a new buffer type that allocates via `cudaMallocManaged()`:

```cpp
// New function: ggml_backend_cuda_buffer_type_managed()
// Returns a ggml_backend_buffer_type_t that:
//   - Allocates with cudaMallocManaged() instead of cudaMalloc()
//   - Reports itself as a GPU buffer (so scheduler routes ops to GPU)
//   - Uses cudaMemAdvise to set preferred location to CPU initially
```

This is modeled on the existing `ggml_backend_cuda_buffer_type()` but swaps the allocation call. The ggml backend buffer API already supports custom buffer types — this is how the split buffer, host buffer, and pinned buffer types work.

**File: `common/arg.cpp`**

Add CLI flag:
```
--expert-cache    Enable CUDA Unified Memory expert caching for MoE models
```

**Testing Phase 1**:
```bash
# Compare output correctness
./build/bin/llama-cli -m models/olmoe.gguf -ngl 99 -ot "exps=CPU" \
  -p "Hello world" -n 50 --seed 42 > /tmp/baseline.txt

./build/bin/llama-cli -m models/olmoe.gguf -ngl 99 --expert-cache \
  -p "Hello world" -n 50 --seed 42 > /tmp/uma.txt

diff /tmp/baseline.txt /tmp/uma.txt  # Must be identical

# Benchmark
./build/bin/llama-bench -m models/olmoe.gguf -ngl 99 -ot "exps=CPU" -p 512 -n 128
./build/bin/llama-bench -m models/olmoe.gguf -ngl 99 --expert-cache -p 512 -n 128
```

At this stage, UMA without prefetching will likely be SLOWER than static CPU offloading due to page fault overhead. That's expected. Phase 2 fixes it.

---

### Phase 2: Gating Pre-Evaluation + Prefetching (~60 lines)

**Goal**: Before graph execution, predict which experts will be activated and prefetch their memory pages to GPU.

**Key insight**: The gating network is tiny (a linear projection: hidden_dim × n_experts per layer). Evaluating it on CPU takes microseconds. The gating output is deterministic — same input always selects the same experts. So we can evaluate gating on CPU before the GPU graph runs, and prefetch the right expert pages.

**File: `src/llama-context.cpp` (in `decode()` or `process_ubatch()`)**

Insert expert prefetch logic between graph building and graph execution:

```cpp
// After: gf = build_graph(...)
// Before: ggml_backend_sched_graph_compute(sched, gf)

if (model.expert_cache_enabled) {
    expert_cache_prefetch(model, ubatch, gf);
}

// Then: ggml_backend_sched_graph_compute(sched, gf)
```

**New file: `src/llama-moe-cache.cpp` + `src/llama-moe-cache.h`**

```cpp
struct ExpertCacheState {
    // Per-layer LRU tracking
    // For each MoE layer: which experts were recently active
    std::vector<std::list<int>> lru_lists;           // per layer, ordered by recency
    std::vector<std::unordered_map<int, 
        std::list<int>::iterator>> lru_maps;          // for O(1) lookup
    
    // Stats
    int64_t hits = 0;
    int64_t misses = 0;
    int64_t prefetches = 0;
};

void expert_cache_prefetch(
    const llama_model & model,
    const llama_ubatch & ubatch, 
    ggml_cgraph * gf
) {
    // For each MoE layer:
    //   1. Get the gating weights tensor (small, always on GPU or CPU)
    //   2. Get the current hidden states (from the previous layer's output)
    //      For the FIRST MoE layer, use the embedding output.
    //      For subsequent layers, use the previous layer's cached hidden state.
    //      SIMPLIFICATION: For phase 2, just use the input embeddings 
    //      as a rough predictor. Accuracy won't be perfect but temporal
    //      locality from LRU covers the remaining misses.
    //   3. Evaluate: softmax(hidden_states @ gate_weights) -> top-k expert indices
    //   4. Call cudaMemPrefetchAsync() for those experts' row ranges
    //   5. Update LRU tracking
    
    for (int il = 0; il < model.hparams.n_layer; il++) {
        if (!model.layers[il].is_moe()) continue;
        
        // Get previously active experts from LRU (hot set prediction)
        auto & lru = state.lru_lists[il];
        
        // Prefetch the top LRU experts (most recently used = most likely needed)
        int prefetch_count = std::min((int)lru.size(), 
                                       model.hparams.n_expert_active * 2);
        for (auto it = lru.begin(); it != lru.end() && prefetch_count > 0; 
             ++it, --prefetch_count) {
            int expert_id = *it;
            prefetch_expert_pages(model, il, expert_id);
        }
    }
}

void prefetch_expert_pages(
    const llama_model & model, int layer, int expert_id
) {
    // Calculate byte offset and size for this expert in the merged tensor
    // Call cudaMemPrefetchAsync for each expert tensor (gate, up, down)
    
    auto & l = model.layers[layer];
    int device = cycled through main gpu...;
    
    for (auto * tensor : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps}) {
        size_t expert_row_bytes = /* rows per expert */ * tensor->nb[1];
        size_t offset = expert_id * expert_row_bytes;
        void * ptr = (char*)tensor->data + offset;
        
        cudaMemPrefetchAsync(ptr, expert_row_bytes, device, /*stream=*/0);
    }
    
    state.prefetches++;
}

void expert_cache_update_lru(
    ExpertCacheState & state, int layer, 
    const std::vector<int> & active_experts
) {
    // Move active experts to front of LRU list for this layer
    auto & lru = state.lru_lists[layer];
    auto & map = state.lru_maps[layer];
    
    for (int e : active_experts) {
        if (auto it = map.find(e); it != map.end()) {
            lru.erase(it->second);
            state.hits++;
        } else {
            state.misses++;
        }
        lru.push_front(e);
        map[e] = lru.begin();
    }
}
```

**Where to get actual expert activation info for LRU update**:

After graph execution, read the gating output tensor to see which experts were actually activated. This is a small tensor (n_tokens × n_experts per layer) that we can read back from GPU.

Alternatively (simpler): use the eval callback to observe gating outputs during execution:

```cpp
// In decode(), before graph compute:
ggml_backend_sched_set_eval_callback(sched, expert_cache_eval_cb, &cache_state);
```

The callback observes gating output tensors (identified by name pattern `"ffn_gate_inp"`) and updates the LRU state. This avoids needing to read tensors back from GPU separately.

**Testing Phase 2**:
```bash
# Correctness (must still match baseline)
./build/bin/llama-cli -m models/olmoe.gguf -ngl 99 --expert-cache \
  -p "Hello world" -n 50 --seed 42 > /tmp/uma_prefetch.txt
diff /tmp/baseline.txt /tmp/uma_prefetch.txt

# Performance (should now be faster than static CPU offload)
./build/bin/llama-bench -m models/olmoe.gguf -ngl 99 --expert-cache -p 512 -n 128

# Cache stats
./build/bin/llama-cli -m models/olmoe.gguf -ngl 99 --expert-cache \
  --expert-cache-stats -p "Write a fibonacci function in Python" -n 200
# Should print: hit_rate=XX% prefetches=XX misses=XX
```

---

### Phase 3: Heuristics (~30 lines)

**Heuristic A: Prefetch timing alignment**

Instead of prefetching all layers' experts before graph execution, issue prefetches layer-by-layer: prefetch layer N+1's experts while layer N is computing. This overlaps transfer with compute.

Implementation: In the eval callback, when observing layer N's gating output, immediately issue `cudaMemPrefetchAsync()` for the predicted layer N+1 experts.

**Heuristic B: Sticky experts via cudaMemAdvise**

After ~50 tokens of warmup, identify experts with high activation frequency and pin them to GPU:

```cpp
if (token_count > 50 && token_count % 50 == 0) {
    for (int il = 0; il < n_layers; il++) {
        for (auto & [expert_id, count] : activation_counts[il]) {
            if (count > threshold) {
                // Tell CUDA to keep this expert's pages on GPU
                cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, device);
            } else {
                // Tell CUDA this expert's pages can live on CPU
                cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, 
                              cudaCpuDeviceId);
            }
        }
    }
}
```

**Testing Phase 3**: Same correctness tests. Benchmark should show improvement.

---

## File Structure (New/Modified Files)

```
MODIFIED:
  src/llama-model.cpp           # ~15 lines: UMA buffer selection in load_tensors()
  src/llama-context.cpp         # ~10 lines: prefetch call in decode()
  ggml/src/ggml-cuda/ggml-cuda.cu  # ~40 lines: managed memory buffer type
  common/arg.cpp                # ~10 lines: CLI flags
  common/common.h               # ~3 lines: new params fields

NEW:
  src/llama-moe-cache.h         # ~30 lines: ExpertCacheState struct, function decls
  src/llama-moe-cache.cpp       # ~120 lines: prefetch logic, LRU, stats, heuristics
  
  tests/test-moe-cache.cpp      # ~200 lines: unit tests (see Testing section)

TOTAL: ~230 lines new, ~80 lines modified
```

---

## Testing Strategy

### Level 1: Output Correctness (Critical, Automated)

**These tests MUST pass. Any divergence means data corruption.**

```bash
#!/bin/bash
# tests/test-expert-cache-correctness.sh

MODEL="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"
PROMPT="Explain the Pythagorean theorem step by step."
SEED=42
N_TOKENS=100

# Baseline: standard CPU offload
./build/bin/llama-cli -m $MODEL -ngl 99 -ot "exps=CPU" \
  -p "$PROMPT" -n $N_TOKENS --seed $SEED --log-disable 2>/dev/null \
  | tail -1 > /tmp/baseline_output.txt

# Test: UMA expert cache
./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
  -p "$PROMPT" -n $N_TOKENS --seed $SEED --log-disable 2>/dev/null \
  | tail -1 > /tmp/uma_output.txt

# Compare
if diff -q /tmp/baseline_output.txt /tmp/uma_output.txt > /dev/null; then
    echo "PASS: Output matches baseline"
else
    echo "FAIL: Output diverges from baseline!"
    diff /tmp/baseline_output.txt /tmp/uma_output.txt
    exit 1
fi

# Test with different seeds
for SEED in 1 2 3 42 123 999; do
    ./build/bin/llama-cli -m $MODEL -ngl 99 -ot "exps=CPU" \
      -p "$PROMPT" -n $N_TOKENS --seed $SEED --log-disable 2>/dev/null \
      | tail -1 > /tmp/baseline_$SEED.txt
    
    ./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
      -p "$PROMPT" -n $N_TOKENS --seed $SEED --log-disable 2>/dev/null \
      | tail -1 > /tmp/uma_$SEED.txt
    
    if ! diff -q /tmp/baseline_$SEED.txt /tmp/uma_$SEED.txt > /dev/null; then
        echo "FAIL: Output diverges at seed=$SEED"
        exit 1
    fi
done
echo "PASS: All seeds match"

# Test with varying context lengths
for CTX in 512 2048 8192; do
    LONG_PROMPT=$(python3 -c "print('word ' * $CTX)")
    ./build/bin/llama-cli -m $MODEL -ngl 99 -ot "exps=CPU" \
      -p "$LONG_PROMPT" -n 50 --seed 42 -c $CTX --log-disable 2>/dev/null \
      | tail -1 > /tmp/baseline_ctx$CTX.txt
    
    ./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
      -p "$LONG_PROMPT" -n 50 --seed 42 -c $CTX --log-disable 2>/dev/null \
      | tail -1 > /tmp/uma_ctx$CTX.txt
    
    if ! diff -q /tmp/baseline_ctx$CTX.txt /tmp/uma_ctx$CTX.txt > /dev/null; then
        echo "FAIL: Output diverges at ctx=$CTX"
        exit 1
    fi
done
echo "PASS: All context lengths match"
```

### Level 2: Performance Benchmarks (Automated, Regression Detection)

```bash
#!/bin/bash
# tests/test-expert-cache-perf.sh

MODEL="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"

echo "=== Baseline: Static CPU Offload ==="
./build/bin/llama-bench -m $MODEL -ngl 99 -ot "exps=CPU" \
  -p 512 -n 128 -r 3 2>&1 | tee /tmp/bench_baseline.txt

echo "=== UMA Expert Cache ==="
./build/bin/llama-bench -m $MODEL -ngl 99 --expert-cache \
  -p 512 -n 128 -r 3 2>&1 | tee /tmp/bench_uma.txt

# Extract t/s and compare
BASELINE_TG=$(grep -oP 'tg\s+\K[\d.]+' /tmp/bench_baseline.txt | tail -1)
UMA_TG=$(grep -oP 'tg\s+\K[\d.]+' /tmp/bench_uma.txt | tail -1)

echo "Baseline TG: $BASELINE_TG t/s"
echo "UMA TG: $UMA_TG t/s"
echo "Speedup: $(python3 -c "print(f'{float('$UMA_TG')/float('$BASELINE_TG'):.2f}x')")"
```

### Level 3: Cache Statistics Validation

```bash
#!/bin/bash
# tests/test-expert-cache-stats.sh

MODEL="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"

# Generate enough tokens to warm up the cache
./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache --expert-cache-stats \
  -p "Write a detailed essay about the history of computing." \
  -n 500 --seed 42 --log-disable 2>&1 | grep "expert_cache" > /tmp/cache_stats.txt

# Parse stats
HIT_RATE=$(grep -oP 'hit_rate=\K[\d.]+' /tmp/cache_stats.txt)
PREFETCHES=$(grep -oP 'prefetches=\K\d+' /tmp/cache_stats.txt)
MISSES=$(grep -oP 'misses=\K\d+' /tmp/cache_stats.txt)

echo "Hit rate: $HIT_RATE%"
echo "Prefetches: $PREFETCHES"
echo "Misses: $MISSES"

# Assert reasonable hit rate (should be >80% after warmup)
python3 -c "
hr = float('$HIT_RATE')
assert hr > 80, f'Hit rate too low: {hr}%'
print(f'PASS: Hit rate {hr}% > 80% threshold')
"
```

### Level 4: Unit Tests (C++)

```cpp
// tests/test-moe-cache.cpp
// Build with: cmake --build build --target test-moe-cache

#include "llama-moe-cache.h"
#include <cassert>
#include <vector>

void test_lru_basic() {
    ExpertCacheState state;
    state.init(/*n_layers=*/2, /*n_experts_per_layer=*/8);
    
    // First access — all misses
    expert_cache_update_lru(state, 0, {3, 5});
    assert(state.misses == 2);
    assert(state.hits == 0);
    
    // Second access same experts — all hits
    expert_cache_update_lru(state, 0, {3, 5});
    assert(state.hits == 2);
    
    // LRU order: 5 is most recent, 3 is second
    assert(state.lru_lists[0].front() == 5);
}

void test_lru_eviction_order() {
    ExpertCacheState state;
    state.init(1, 8);
    
    // Access experts 0,1,2,3 in order
    expert_cache_update_lru(state, 0, {0});
    expert_cache_update_lru(state, 0, {1});
    expert_cache_update_lru(state, 0, {2});
    expert_cache_update_lru(state, 0, {3});
    
    // LRU order should be: 3(front), 2, 1, 0(back)
    auto & lru = state.lru_lists[0];
    auto it = lru.begin();
    assert(*it++ == 3);
    assert(*it++ == 2);
    assert(*it++ == 1);
    assert(*it++ == 0);
    
    // Re-access expert 0 — moves to front
    expert_cache_update_lru(state, 0, {0});
    assert(lru.front() == 0);
}

void test_lru_cross_layer_independence() {
    ExpertCacheState state;
    state.init(2, 8);
    
    expert_cache_update_lru(state, 0, {5});
    expert_cache_update_lru(state, 1, {3});
    
    // Layer 0 and layer 1 have independent LRU lists
    assert(state.lru_lists[0].front() == 5);
    assert(state.lru_lists[1].front() == 3);
}

void test_hit_rate_calculation() {
    ExpertCacheState state;
    state.init(1, 8);
    
    expert_cache_update_lru(state, 0, {1, 2}); // 2 misses
    expert_cache_update_lru(state, 0, {1, 2}); // 2 hits
    expert_cache_update_lru(state, 0, {1, 3}); // 1 hit, 1 miss
    
    // 3 hits, 3 misses = 50%
    assert(state.hits == 3);
    assert(state.misses == 3);
    assert(state.hit_rate() == 50.0f);
}

void test_stats_reset() {
    ExpertCacheState state;
    state.init(1, 8);
    
    expert_cache_update_lru(state, 0, {1});
    state.reset_stats();
    assert(state.hits == 0);
    assert(state.misses == 0);
    // LRU state should NOT be reset (only stats)
    assert(state.lru_lists[0].front() == 1);
}

int main() {
    test_lru_basic();
    test_lru_eviction_order();
    test_lru_cross_layer_independence();
    test_hit_rate_calculation();
    test_stats_reset();
    
    printf("All MoE cache tests passed.\n");
    return 0;
}
```

### Level 5: Stress Test

```bash
#!/bin/bash
# tests/test-expert-cache-stress.sh
# Run long generation to check for memory leaks, crashes, degradation

MODEL="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"

# Generate 2000 tokens — enough to exercise eviction many times
./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
  -p "Write a very long and detailed tutorial about building a web application from scratch. Cover frontend, backend, database, deployment, testing, and monitoring." \
  -n 2000 --seed 42 --expert-cache-stats 2>&1 | tail -5

# Check nvidia-smi for memory leaks
nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

---

## Implementation Notes for Claude Code

### Critical: How Expert Tensors Work in llama.cpp

Expert weight tensors are MERGED — all experts in one layer share a single tensor:

```
blk.5.ffn_gate_exps.weight  — contains ALL 128 experts' gate projections
blk.5.ffn_up_exps.weight    — contains ALL 128 experts' up projections  
blk.5.ffn_down_exps.weight  — contains ALL 128 experts' down projections
```

The MoE graph dispatch selects the active experts via row indexing. You do NOT need to split these tensors. The CUDA Unified Memory approach works on the merged tensor directly — you prefetch specific row ranges corresponding to active experts.

To calculate the byte offset for expert `e` in a merged tensor:
```cpp
// For a 2D tensor with shape [expert_ffn_dim * n_experts, hidden_dim]
size_t rows_per_expert = tensor->ne[1] / n_experts;  
size_t expert_offset = e * rows_per_expert * tensor->nb[1];
size_t expert_size = rows_per_expert * tensor->nb[1];
```

### Critical: cudaMallocManaged Requirements

- Linux only (full support). Windows has limited UMA support.
- GPU compute capability >= 6.0 (Pascal+). RTX 3090 = 8.6, works fine.
- The CUDA driver manages page migration at 2MB granularity.
- `cudaMemPrefetchAsync()` is a hint, not a guarantee. The driver may ignore it.
- Pages prefetched to GPU are automatically evicted under memory pressure.

### Critical: Graph Is Rebuilt Every Forward Pass

The computation graph is rebuilt for every token. This means tensor pointers in the graph can change between forward passes. However, model weight tensor data pointers (tensor->data) are stable across the model's lifetime — they're set once during loading. The UMA allocation affects tensor->data, which is stable.

### Critical: Don't Break the Non-UMA Path

All changes must be behind the `--expert-cache` flag. When the flag is not set, behavior must be identical to current llama.cpp. The existing `--cpu-moe` and `-ot exps=CPU` paths must continue to work.

### Detecting MoE Expert Tensors

Expert tensors can be identified by name pattern. The regex used by `--cpu-moe` is:
```
blk\.(\d+)\.ffn_(up|down|gate)_exps
```

Use the same pattern to identify which tensors should use UMA allocation.

### The Eval Callback for LRU Updates

`ggml_backend_sched_set_eval_callback()` fires for each node during graph computation. You can observe the gating output tensor (named `ffn_gate_inp_softmax` or similar) to learn which experts were actually activated, then update LRU state. The callback signature:

```cpp
bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        // Return true if we want to observe this tensor
        return strstr(t->name, "ffn_moe") != nullptr;
    }
    // t contains the tensor data — read expert indices from gating output
    // Update LRU here
    return true; // continue execution
}
```

---

## Success Criteria

1. **Correctness**: Output is bit-identical to baseline for all test seeds and context lengths
2. **Performance**: Measurable speedup over `--cpu-moe` on any MoE model (even 10% counts)
3. **Stability**: No crashes, memory leaks, or performance degradation over 2000+ token generations
4. **Non-regression**: All existing llama.cpp tests pass, `--cpu-moe` path unchanged
5. **Model-agnostic**: Works with any MoE model (OLMoE, Mixtral, Qwen3-MoE, Mistral Small 4) without model-specific code

---

## Future Work (Not in Scope)

- SSD/NVMe tier via mmap (enables unquantized FP16 models exceeding RAM)
- Manual expert cache with explicit GPU buffer pool (higher performance ceiling)
- Expert tensor coalescing at load time (better page locality)
- Cache-aware routing (modify gating to prefer cached experts)
- Per-layer adaptive cache sizing
